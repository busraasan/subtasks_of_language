from torch.utils.data import DataLoader, Dataset
from functools import partial
import torch
from rich.progress import track
from transformer_lens import utils
import torch.nn.functional as F

def patch_head_vector_at_pos(
    clean_head_vector,
    hook,
    head_index,
    pos_index,
    corrupted_cache,
    answer_tokens=None,
    is_multitoken=False):

    if pos_index == None:
        clean_head_vector[:, :, head_index, :] = corrupted_cache[hook.name][:, :, head_index, :]
    
    elif is_multitoken:

        if answer_tokens is None:
            raise ValueError("answer_tokens must be provided for multi-token patching")
        L = len(answer_tokens)
        Tc = clean_head_vector.shape[1]  # sequence length

        # Compute the answer token positions
        positions = [(Tc - L - 1) + k for k in range(L)]

        for pos in positions:
            clean_head_vector[:, pos, head_index, :] = corrupted_cache[hook.name][:, pos, head_index, :]
    else:
        clean_head_vector[:, pos_index, head_index, :] = corrupted_cache[hook.name][:, pos_index, head_index, :]
    return clean_head_vector

def cache_activation_hook(
    activation,
    hook,
    my_cache={}):
    #print("HOOK NAME:", hook.name)
    my_cache[hook.name] = activation
    return activation

def patch_full_residual_component(
    corrupted_residual_component, #: Float[torch.Tensor, "batch pos d_model"],
    hook,
    pos_index,
    corrupted_cache,
    answer_tokens=None,
    is_multitoken=False):
    
    if pos_index == None:
        corrupted_residual_component[:, :, :] = corrupted_cache[hook.name][:, :, :]
    elif is_multitoken:

        if answer_tokens is None:
            raise ValueError("answer_tokens must be provided for multi-token patching")
        L = len(answer_tokens)
        Tc = corrupted_residual_component.shape[1]  # sequence length

        # Compute the answer token positions
        positions = [(Tc - L - 1) + k for k in range(L)]

        for pos in positions:
            corrupted_residual_component[:, pos, :] = corrupted_cache[hook.name][:, pos, :]
    else:
        corrupted_residual_component[:, pos_index, :] = corrupted_cache[hook.name][:, pos_index, :]
    return corrupted_residual_component

def logits_to_ave_logit_diff(logits, answer_tokens, per_prompt=True):
    # Only the final logits are relevant for the answer
    final_logits = logits[:, -1, :]

    if isinstance(answer_tokens, list):
        diffs = []
        for ans_tok in answer_tokens:
            try:
                ans_logits = final_logits.gather(dim=-1, index=ans_tok)
            except RuntimeError as e:
                idx = ans_tok.long().unsqueeze(0)
                ans_logits = final_logits.gather(dim=-1, index=idx)
            diff = ans_logits[:, 0] - ans_logits[:, 1]              # [batch]
            diffs.append(diff)
        # stack and average across list dimension
        answer_logit_diff = torch.stack(diffs, dim=0).mean(dim=0)   # [batch]
    else:
        # Normal single-pair case
        ans_logits = final_logits.gather(dim=-1, index=answer_tokens)  # [batch, 2]
        answer_logit_diff = ans_logits[:, 0] - ans_logits[:, 1]        # [batch]

    if per_prompt:
        return answer_logit_diff
    else:
        return answer_logit_diff.mean()
    
def _kl_from_logits(p_logits: torch.Tensor, q_logits: torch.Tensor, dim: int = -1):
    """
    D_KL(P || Q) where P = softmax(p_logits), Q = softmax(q_logits).
    Reduces over vocab only; preserves batch dim.
    """
    
    log_probs_p = torch.log_softmax(p_logits, dim=dim)
    log_probs_q = torch.log_softmax(q_logits, dim=dim)
    p = log_probs_p.exp()
    topk = 5

    # print("Top tokens in P and Q")
    # values, indices = torch.topk(log_probs_p[0], 5)
    # for v, i in zip(values, indices):
    #     print(f"{i.item():5d} -> {v.item():.4f}")

    # values, indices = torch.topk(log_probs_q[0], 5)
    # for v, i in zip(values, indices):
    #     print(f"{i.item():5d} -> {v.item():.4f}")

    return F.kl_div(log_probs_q, log_probs_p, log_target=True, reduction="none").sum(dim=dim)

def multitoken_patch_effect_KL(
    patched_logits: torch.Tensor,
    clean_logits: torch.Tensor,
    corrupt_logits: torch.Tensor,
    answer_tokens: list[int],
    per_prompt: bool = True,
    is_multitoken: bool = False,
    reduce_over_span: str = "mean",   # "mean" or "sum"
):
    """
    Patching effect based on KL divergence over a multi-token answer span.

    Δ = D_KL(Pcl || P*) - D_KL(Pcl || Ppt)
    """

    if len(answer_tokens) == 0:
        raise ValueError("answer_tokens must contain at least one index.")

    # length of answer
    L = len(answer_tokens) if not hasattr(answer_tokens, "shape") else answer_tokens.shape[-1]
    if L <= 0:
        raise ValueError("answer_tokens must have length >= 1")

    Bc, Tc, Vc = clean_logits.shape
    Bp, Tp, Vp = patched_logits.shape
    Bx, Tx, Vx = corrupt_logits.shape
    if not (Bc == Bp == Bx):
        raise ValueError("Batch sizes must match across runs.")

    if Tc - L - 1 < 0 or Tp - L - 1 < 0 or Tx - L - 1 < 0:
        raise ValueError("Not enough prefix tokens before the answer in one of the runs.")

    diffs = []
    for k in range(L):
        if is_multitoken:
            pos_c = (Tc - L - 1) + k   # predicts token k
            pos_p = (Tp - L - 1) + k
            pos_x = (Tx - L - 1) + k
        else:
            pos_c = pos_p = pos_x = -1

        # KL(Pcl || P*)  -- clean vs corrupt
        kl_clean_corrupt = _kl_from_logits(
            clean_logits[:, pos_c, :], corrupt_logits[:, pos_x, :], dim=-1
        ) # over the vocab
        # KL(Pcl || Ppt) -- clean vs patched
        kl_clean_patched = _kl_from_logits(
            clean_logits[:, pos_c, :], patched_logits[:, pos_p, :], dim=-1
        ) # over the vocab

        # difference
        diffs.append(kl_clean_corrupt - kl_clean_patched) # for each answer token position calculate the difference.

    # [L, batch]
    diffs = torch.stack(diffs, dim=0) 

    if reduce_over_span == "sum":
        out = diffs.sum(dim=0)  # [batch]
    else:
        out = diffs.mean(dim=0)  # [batch]

    return out if per_prompt else out.mean()


def multitoken_logits_to_KL_div(
    logits: torch.Tensor,
    clean_logits: torch.Tensor,
    answer_tokens,
    per_prompt: bool = True,
    is_multitoken: bool = False,
    reduce_over_span: str = "mean",   # "mean" or "sum"
):
    """
    KL over a multi-token answer span using teacher forcing.

    Args:
        logits:        [batch, seq_len, vocab]  (patched/corrupted run)
        clean_logits:  [batch, seq_len, vocab]  (clean/reference run)
        per_prompt:    if True, return [batch]; else return scalar mean over batch.
        reduce_over_span: "mean" (default) or "sum" over the answer span positions.

    Returns:
        Tensor of shape [batch] if per_prompt else a scalar tensor.
    """
    if len(answer_tokens) == 0:
        raise ValueError("answer_token_indices must contain at least one index.")

    # For each answer token at j, the model predicts it at position j-1
    # answer length
    L = len(answer_tokens) if not hasattr(answer_tokens, "shape") else answer_tokens.shape[-1]
    if L <= 0:
        raise ValueError("answer_tokens must have length >= 1")

    Bc, Tc, Vc = clean_logits.shape
    Bp, Tp, Vp = logits.shape
    if Bc != Bp:
        raise ValueError("Batch sizes must match for clean and patched logits.")

    # Need at least one prefix token before the first answer token in both runs
    if Tc - L - 1 < 0 or Tp - L - 1 < 0:
        raise ValueError("Not enough prefix tokens before the answer in one of the runs.")
    kl_list = []

    for k in range(L):
        
        if is_multitoken:
            pos_c = (Tc - L - 1) + k   # predicts clean answer token k
            pos_p = (Tp - L - 1) + k   # predicts patched answer token k
        else:
            pos_c = -1
            pos_p = -1

        kl_k = _kl_from_logits(
            clean_logits[:, pos_c, :],   # P (reference distribution)
            logits[:, pos_p, :],         # Q (current (patched) distribution)
            dim=-1
        )
        kl_list.append(kl_k)

    kl_stack = torch.stack(kl_list, dim=0)  # [span_len, batch]

    if reduce_over_span == "sum":
        kl_over_span = kl_stack.sum(dim=0)   # [batch]
    else:
        kl_over_span = kl_stack.mean(dim=0)  # [batch]

    return kl_over_span if per_prompt else kl_over_span.mean()


def path_patching(model, receiver_nodes, source_tokens, patch_tokens, ans_tokens, component='z', position=-1, freeze_mlps=False, indirect_patch=False, truncate_to_max_layer=True, metric="logit_diff", is_multitoken=False):
    model.reset_hooks(including_permanent=True)
    """
    Noising: (corrupt -> clean), senders set to corrupt activations
    """
    #print("Patching component...", component)

    # Running cache for clean prompt
    
    clean_logits, clean_cache = model.run_with_cache(source_tokens)
    if metric == "logit_diff":
        clean_logit_diff = logits_to_ave_logit_diff(clean_logits, ans_tokens)

    # label_tokens = ans_tokens[:, 0]
    # logit values (pre-softmax scores) that the model assigned to gold answer token at the final position
    # when we run the clean prompt
    # clean_label_logits = clean_logits[:, -1][list(range(len(clean_logits))), label_tokens]

    # Running cache for corrupt prompt
    corr_logits, corr_cache = model.run_with_cache(patch_tokens)
    if metric == "logit_diff":
        corrupt_logit_diff = logits_to_ave_logit_diff(corr_logits, ans_tokens)

    patched_head_pq_diff = torch.zeros(model.cfg.n_layers, model.cfg.n_heads)

    def add_hook_to_attn(attn_block, hook_fn):
        if component=='v':
            attn_block.hook_v.add_hook(hook_fn)
        elif component=='q':
            attn_block.hook_q.add_hook(hook_fn)
        elif component == 'k':
            attn_block.hook_k.add_hook(hook_fn)
        elif component == 'z':
            attn_block.hook_z.add_hook(hook_fn)
        else:
            raise Exception(f"Component must be q,k,v, or z. You passed {component}")
        
    max_layer = model.cfg.n_layers
    if truncate_to_max_layer: # don’t patch from layers after your receivers, we are interested in how much of s’s signal flows into r
        # Only run the sender–receiver intervention up to the receiver layer(s). 
        # Stop there, let those receivers recompute, and then measure their effect on the final output
        target_layers = [r[0] for r in receiver_nodes]
        for t in target_layers:
            if type(t)==int:
                max_layer = min(t, max_layer)
        if max_layer < model.cfg.n_layers:
            max_layer+=1 # because we want to go up to max layer inclusive

    for layer in track(list(range(max_layer))):
        for head_index in range(model.cfg.n_heads):

            model.reset_hooks(including_permanent=True)
            # Skip if the current head in the layer is in receivers
            if (layer, head_index) in receiver_nodes:
                continue
            
            # “hook the receivers” = attach functions to the receiver modules/heads 
            # so that when the model runs, you intercept and record their activations.
            # cache the values before overwriting them when proceed to a later layer
            receiver_cache = {}
            for recv_layer, recv_head in receiver_nodes:
                # hook for recording activations from receivers
                cache_fn = partial(cache_activation_hook, my_cache=receiver_cache)
                if recv_head is None:
                    # Whole layer is the receiver
                    # In that case, attach the caching hook directly to that module.
                    hook_name = utils.get_act_name("resid_post", recv_layer)
                    model.add_hook(hook_name, cache_fn)
                else:
                    # If receiver is a specific head, then attach the cache hook to the right stream of that head.
                    add_hook_to_attn(model.blocks[recv_layer].attn, cache_fn)

            # Add the hooks for the sender nodes layer, head_index
            # hook function actually patches the activations of the corrupted run to the clean run
            # Sender head --> patch from corrupted
            hook_fn = partial(patch_head_vector_at_pos, head_index=head_index, pos_index=position, corrupted_cache=corr_cache, is_multitoken=is_multitoken, answer_tokens=ans_tokens)
            model.blocks[layer].attn.hook_z.add_hook(hook_fn)

            # You want to isolate the effect of just one sender head. All MLPs and other heads should act exactly the same in the clean run.
            # Forcibly replace with the cached value from the clean run
            receiver_heads  = {(L,h) for (L,h) in receiver_nodes if h is not None}
            receiver_layers = {L     for (L,h) in receiver_nodes if h is None}
            
            for freeze_layer in list(range(model.cfg.n_layers)):

                is_recv_layer = freeze_layer in receiver_layers

                if freeze_mlps:
                    hook_fn = partial(patch_full_residual_component, pos_index=position, corrupted_cache=clean_cache, is_multitoken=is_multitoken, answer_tokens=ans_tokens)
                    model.blocks[freeze_layer].hook_mlp_out.add_hook(hook_fn)

                # For all heads except the sender head you’re currently testing, their z outputs are also patched back to the clean-cache version.
                for freeze_head in range(model.cfg.n_heads):

                    if freeze_layer == layer and freeze_head == head_index:
                        continue

                    if (freeze_layer, freeze_head) in receiver_heads or is_recv_layer:  # don't freeze receivers
                        continue

                    hook_fn = partial(patch_head_vector_at_pos, head_index=freeze_head, pos_index=position, corrupted_cache=clean_cache, is_multitoken=is_multitoken, answer_tokens=ans_tokens) 
                    model.blocks[freeze_layer].attn.hook_z.add_hook(hook_fn)

            # Run with the original tokens with the layer, head_index as a sender node
            # sender = corrupt, others = clean
            interv_logits, interv_cache = model.run_with_cache(source_tokens)

            # When we run this with all hooks,
            # receiver_cache should be filled with receiver activations
            model.reset_hooks()

            # Now patch back in the receiver nodes that are changed by the sender nodes
            fwd_hooks = []
            for recv_layer, recv_head in receiver_nodes:
                if recv_head is None:
                    #print("HOOK", recv_layer, receiver_cache)
                    hook_name = utils.get_act_name("resid_post", recv_layer)
                    hook_fn = partial(patch_full_residual_component, pos_index=position, corrupted_cache=receiver_cache, is_multitoken=is_multitoken, answer_tokens=ans_tokens)
                    fwd_hooks.append((hook_name, hook_fn))
                else:
                    hook_fn = partial(patch_head_vector_at_pos, head_index=recv_head, pos_index=position, corrupted_cache=receiver_cache, is_multitoken=is_multitoken, answer_tokens=ans_tokens)
                    fwd_hooks.append((utils.get_act_name(component, int(recv_layer), component), hook_fn))

            # for name,_ in fwd_hooks:
            #     assert name in interv_cache and name in clean_cache
            #     delta = (receiver_cache[name] - clean_cache[name]).abs()[:, position].max().item()
            #     print(name, delta)   # should be > 0 for receivers


            patched_logits = model.run_with_hooks(
                source_tokens,
                fwd_hooks = fwd_hooks,
                return_type="logits"
            )

            # if patched_logits.mean() != clean_logits.mean():
            #     print("PATCHED AND CLEAN ARE DIFFERENT!")

            # diff = (patched_logits - clean_logits).abs()
            # if (diff > 1e-6).any():
            #     print("max diff:", diff.max().item())
            #     print("any diff?", (diff > 1e-6).any().item())

            if metric == "kl_divergence":

                # for denoising (clean -> corrupt) use the following metric. But you need to change the cache
                # configurations in this code.
                # TODO: implement separate functions for denoising and noising patching
                # patched_clean_diff = multitoken_patch_effect_KL(
                #     patched_logits, clean_logits, corr_logits, ans_tokens,
                #     is_multitoken=is_multitoken
                # )

                # for noising
                patched_clean_diff = multitoken_logits_to_KL_div(patched_logits, clean_logits, ans_tokens, is_multitoken=is_multitoken)
                corr_clean_diff = multitoken_logits_to_KL_div(corr_logits, clean_logits, ans_tokens, is_multitoken=is_multitoken)

                # % of behavior harmed
                normalized_kl = patched_clean_diff / (corr_clean_diff + 1e-8)
                patched_head_pq_diff[layer, head_index] = normalized_kl.item() * 100
                del patched_clean_diff

            elif metric == "logit_diff":
                patched_logit_diff = logits_to_ave_logit_diff(patched_logits, ans_tokens)
                patched_logit_diff = (patched_logit_diff - clean_logit_diff)/(corrupt_logit_diff-clean_logit_diff + 1e-8)
                # patched_logit_diff = (patched_logit_diff - corrupt_logit_diff)/(clean_logit_diff-corrupt_logit_diff + 1e-8)

                # 0 -> no harm, 100 -> a lot harm, Can dip <0 (better than clean) or >100 (worse than corrupt)
                patched_head_pq_diff[layer, head_index] = patched_logit_diff.item() * 100
                del patched_logit_diff
            
            del patched_logits
            
    return patched_head_pq_diff