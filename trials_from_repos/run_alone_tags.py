import os
import pathlib
from typing import List, Optional, Union

import torch
import numpy as np
import yaml
import pickle
import einops
from fancy_einsum import einsum


import transformer_lens.utils as utils
from transformer_lens.hook_points import (
    HookedRootModule,
    HookPoint,
)  # Hooking utilities
from transformer_lens import HookedTransformer, HookedTransformerConfig, FactoredMatrix, ActivationCache
import transformer_lens.patching as patching

from torch import Tensor
from tqdm.notebook import tqdm
from jaxtyping import Float, Int, Bool
from typing import List, Optional, Callable, Tuple, Dict, Literal, Set
from rich import print as rprint

from typing import List, Union
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re

from functools import partial

from torchtyping import TensorType as TT

from path_patching import Node, IterNode, path_patch, act_patch
from neel_plotly import imshow as imshow_n

from utils.visualization import get_attn_head_patterns
from utils.circuit_analysis import get_logit_diff, logit_diff_denoising, logit_diff_noising

tag_to_run = "preposition"
device = "cuda:1"

update_layout_set = {
    "xaxis_range", "yaxis_range", "hovermode", "xaxis_title", "yaxis_title", "colorbar", "colorscale", "coloraxis", "title_x", "bargap", "bargroupgap", "xaxis_tickformat",
    "yaxis_tickformat", "title_y", "legend_title_text", "xaxis_showgrid", "xaxis_gridwidth", "xaxis_gridcolor", "yaxis_showgrid", "yaxis_gridwidth", "yaxis_gridcolor",
    "showlegend", "xaxis_tickmode", "yaxis_tickmode", "xaxis_tickangle", "yaxis_tickangle", "margin", "xaxis_visible", "yaxis_visible", "bargap", "bargroupgap"
}

def imshow_p(tensor, renderer=None, **kwargs):
    kwargs_post = {k: v for k, v in kwargs.items() if k in update_layout_set}
    kwargs_pre = {k: v for k, v in kwargs.items() if k not in update_layout_set}
    facet_labels = kwargs_pre.pop("facet_labels", None)
    border = kwargs_pre.pop("border", False)
    if "color_continuous_scale" not in kwargs_pre:
        kwargs_pre["color_continuous_scale"] = "RdBu"
    if "margin" in kwargs_post and isinstance(kwargs_post["margin"], int):
        kwargs_post["margin"] = dict.fromkeys(list("tblr"), kwargs_post["margin"])
    fig = px.imshow(utils.to_numpy(tensor), color_continuous_midpoint=0.0, **kwargs_pre)
    if facet_labels:
        for i, label in enumerate(facet_labels):
            fig.layout.annotations[i]['text'] = label
    if border:
        fig.update_xaxes(showline=True, linewidth=1, linecolor='black', mirror=True)
        fig.update_yaxes(showline=True, linewidth=1, linecolor='black', mirror=True)
    # things like `xaxis_tickmode` should be applied to all subplots. This is super janky lol but I'm under time pressure
    for setting in ["tickangle"]:
      if f"xaxis_{setting}" in kwargs_post:
          i = 2
          while f"xaxis{i}" in fig["layout"]:
            kwargs_post[f"xaxis{i}_{setting}"] = kwargs_post[f"xaxis_{setting}"]
            i += 1
    fig.update_layout(**kwargs_post)
    #fig.show(renderer=renderer)
    save_path = f"result_act_dataset_size_tag_{tag_to_run}.html"
    if save_path != None:
        fig.write_html(save_path)


def hist_p(tensor, renderer=None, **kwargs):
    kwargs_post = {k: v for k, v in kwargs.items() if k in update_layout_set}
    kwargs_pre = {k: v for k, v in kwargs.items() if k not in update_layout_set}
    names = kwargs_pre.pop("names", None)
    if "barmode" not in kwargs_post:
        kwargs_post["barmode"] = "overlay"
    if "bargap" not in kwargs_post:
        kwargs_post["bargap"] = 0.0
    if "margin" in kwargs_post and isinstance(kwargs_post["margin"], int):
        kwargs_post["margin"] = dict.fromkeys(list("tblr"), kwargs_post["margin"])
    fig = px.histogram(x=tensor, **kwargs_pre).update_layout(**kwargs_post)
    if names is not None:
        for i in range(len(fig.data)):
            fig.data[i]["name"] = names[i // 2]
    fig.show(renderer)


model = HookedTransformer.from_pretrained(
    #"gpt2-small",
    "gemma-2b",
    center_unembed=True,
    center_writing_weights=True,
    fold_ln=True,
    refactor_factored_attn_matrices=False,
    #hf_model=source_model,
    device = device
)

import pandas as pd
import json

dataset_name = "penn_pos_dataset_balanced.json"
with open("../subtasks_pos/pos_cf_datasets/"+dataset_name, "r", encoding="utf-8") as f:
    tv_data = json.load(f)

tag_set = ["noun", "pronoun", "verb", "adverb", "adjective", "preposition", "particle", "determiner", "conjunction", "number"]

import ast 

template = """Sentence: The cat chased the mouse.
POS tag: noun
Answer: cat

Sentence: She went to the market.
POS tag: pronoun
Answer: She

Sentence: Birds fly across the sky.
POS tag: verb
Answer: fly

Sentence: He quickly closed the door.
POS tag: adverb
Answer: quickly

Sentence: The tall man opened the door.
POS tag: adjective
Answer: tall

Sentence: {sentence}\nPOS tag: {tag}\nAnswer:"""

item = tv_data[2]
sentence = item["Sentence"].replace("\"","").replace(" .",".")
example_answer = item["Answer"].replace("\"","")
tag = item["POS tag"].replace("\"","")

prompt = template.format(sentence=sentence, tag=tag)
print(sentence)
print(example_answer)

utils.test_prompt(prompt, example_answer, model, prepend_bos=True, top_k=5)

# Prepare corrupted and clean prompts
prompts = []
# pip install nltk pandas
import json
import re
from typing import List, Dict, Tuple
import pandas as pd
import nltk

# Make sure these are available once in your environment:
import nltk

def ensure_nltk_data():
    # Where NLTK will look; add a custom path if you want a local cache
    # nltk.data.path.append("/path/to/nltk_data")

    checks = [
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),                  # NLTK >= 3.8
        ("tokenizers/punkt_tab/english", "punkt_tab"),          # some installs expose language subdir
    ]
    for resource_path, package in checks:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(package, quiet=False)
            except Exception as e:
                print(f"Failed to download {package}: {e}")

ensure_nltk_data()

COARSE_TAGS = [
    "adjective","adverb","conjunction","determiner","noun",
    "number","other","particle","preposition","pronoun","verb"
]

# Penn tag -> coarse tag mapping
PENN_TO_COARSE = {
    # adjectives
    "JJ":"adjective","JJR":"adjective","JJS":"adjective",
    # adverbs
    "RB":"adverb","RBR":"adverb","RBS":"adverb","WRB":"adverb",
    # conjunctions
    "CC":"conjunction",
    # determiners
    "DT":"determiner","PDT":"determiner","WDT":"determiner",
    # nouns
    "NN":"noun","NNS":"noun","NNP":"noun","NNPS":"noun",
    # numbers
    "CD":"number",
    # particles
    "RP":"particle",
    # prepositions / subordinating conjunctions
    "IN":"preposition",
    # pronouns
    "PRP":"pronoun","PRP$":"pronoun","WP":"pronoun","WP$":"pronoun",
    # verbs
    "VB":"verb","VBD":"verb","VBG":"verb","VBN":"verb","VBP":"verb","VBZ":"verb",
    # everything else -> other
}

TOKENIZER_PUNCT_RE = re.compile(r"^\W+$")

def tokenize_and_tag(sentence: str) -> List[Tuple[str,str]]:
    # Basic tokenization + POS tag
    tokens = nltk.word_tokenize(sentence)
    # optionally drop pure punctuation tokens from tagging/positioning
    toks_for_tag = [t for t in tokens if not TOKENIZER_PUNCT_RE.match(t)]
    tagged = nltk.pos_tag(toks_for_tag)
    return tagged

def coarse_bucket(tag: str) -> str:
    return PENN_TO_COARSE.get(tag, "other")

def annotate_row(sentence: str) -> Dict[str, object]:
    tagged = tokenize_and_tag(sentence)

    # Initialize buckets
    data = {"Sentence": sentence}
    for c in COARSE_TAGS:
        data[c] = []
        data[f"{c}_pos"] = []

    # Fill buckets
    for idx, (tok, penntag) in enumerate(tagged):
        coarse = coarse_bucket(penntag)
        data[coarse].append(tok)
        data[f"{coarse}_pos"].append(idx)

    return data

def build_dataframe(items: List[Dict[str, str]]) -> pd.DataFrame:
    rows = []
    for obj in items:
        sent = obj["Sentence"]
        rows.append(annotate_row(sent))
    # Ensure all columns exist and are ordered as requested
    ordered_cols = (
        ["Sentence","adjective","adverb","conjunction","determiner","noun",
         "number","other","particle","preposition","pronoun","verb",
         "adjective_pos","adverb_pos","conjunction_pos","determiner_pos",
         "noun_pos","number_pos","other_pos","particle_pos",
         "preposition_pos","pronoun_pos","verb_pos"]
    )
    df = pd.DataFrame(rows)
    # In case some columns are missing (no instances), add them as empty lists
    for col in ordered_cols:
        if col not in df:
            df[col] = [[] for _ in range(len(df))]
    return df[ordered_cols]


df = build_dataframe(tv_data)

coarse_tags = ["adjective","noun","verb","adverb","preposition","particle",
               "determiner","conjunction","number","pronoun","other"]

for i in range(0, len(df), 1):

    for tag in [tag_to_run]:

        item = df.iloc[i]
        print(item)
    
        if item[tag] == "[]":
            continue
        
        sentence = item["Sentence"].replace("\"","").replace(" .",".").replace("[", "").replace("%", "")
        tag = tag
        prompt = template.format(sentence=sentence, tag=tag)
        if not isinstance(item[tag], list):
            clean_answer = ast.literal_eval(item[tag])[0].replace("\"","")
        else:
            if item[tag] == []:
                continue
            clean_answer = item[tag][0].replace("\"","")
        clean_tokens = model.to_tokens(clean_answer, prepend_bos=False)
        
        if clean_tokens.shape[1] > 1:
            continue 

        corr_words_list = []
        for other_tag in coarse_tags:
            if other_tag != tag:

                if not isinstance(item[other_tag], list):
                    item[other_tag] = ast.literal_eval(item[other_tag])
                else:
                    if item[other_tag] == []:
                        continue
                    
                for corr in item[other_tag]:
                    
                    if "[" in corr or "'" in corr:
                        continue
                    else:
                        corr_words_list.append(corr.replace("\"",""))

        answer_tokens_list = []
        answers_list = []
        for word in corr_words_list:
            corr_tokens = model.to_tokens(word, prepend_bos=False)
            
            if corr_tokens.shape[1] > 1:
                continue
            
            answer_tokens_list.append(torch.stack([clean_tokens, corr_tokens], dim=-1).long())
            answers_list.append((clean_answer, word.replace("\"","")))

        prompts.append(
            {
                "clean_input":template.format(sentence=sentence, tag=tag),
                "corr_input":template.format(sentence=sentence, tag="null"),
                "answers_input_list": answers_list,
                "clean_prompt":model.to_tokens(template.format(sentence=sentence, tag=tag), prepend_bos=False),
                "corr_prompt":model.to_tokens(template.format(sentence=sentence, tag="null"), prepend_bos=False),
                "answers_list": answer_tokens_list
            }
        )


# Prepare corrupted and clean prompts
prompts = []

for i in range(0, len(df), 1):

    for tag in ["preposition"]:

        item = df.iloc[i]
        print(item)
    
        if item[tag] == "[]":
            continue
        
        sentence = item["Sentence"].replace("\"","").replace(" .",".").replace("[", "").replace("%", "")
        tag = tag
        prompt = template.format(sentence=sentence, tag=tag)
        if not isinstance(item[tag], list):
            clean_answer = ast.literal_eval(item[tag])[0].replace("\"","")
        else:
            if item[tag] == []:
                continue
            clean_answer = item[tag][0].replace("\"","")
        clean_tokens = model.to_tokens(clean_answer, prepend_bos=False)
        
        if clean_tokens.shape[1] > 1:
            continue 

        corr_words_list = []
        for other_tag in coarse_tags:
            if other_tag != tag:

                if not isinstance(item[other_tag], list):
                    item[other_tag] = ast.literal_eval(item[other_tag])
                else:
                    if item[other_tag] == []:
                        continue
                    
                for corr in item[other_tag]:
                    
                    if "[" in corr or "'" in corr:
                        continue
                    else:
                        corr_words_list.append(corr.replace("\"",""))

        answer_tokens_list = []
        answers_list = []
        for word in corr_words_list:
            corr_tokens = model.to_tokens(word, prepend_bos=False)
            
            if corr_tokens.shape[1] > 1:
                continue
            
            answer_tokens_list.append(torch.stack([clean_tokens, corr_tokens], dim=-1).long())
            answers_list.append((clean_answer, word.replace("\"","")))

        prompts.append(
            {
                "clean_input":template.format(sentence=sentence, tag=tag),
                "corr_input":template.format(sentence=sentence, tag="null"),
                "answers_input_list": answers_list,
                "clean_prompt":model.to_tokens(template.format(sentence=sentence, tag=tag), prepend_bos=False),
                "corr_prompt":model.to_tokens(template.format(sentence=sentence, tag="null"), prepend_bos=False),
                "answers_list": answer_tokens_list
            }
        )

def logit_diff_denoising(
    logits: Float[Tensor, "batch seq d_vocab"],
    answer_tokens: Float[Tensor, "batch n_pairs 2"],
    flipped_logit_diff: float,
    clean_logit_diff: float,
    return_tensor: bool = False,
) -> Float[Tensor, ""]:
    '''
    Linear function of logit diff, calibrated so that it equals 0 when performance is
    same as on flipped input, and 1 when performance is same as on clean input.
    '''
    patched_logit_diff = get_logit_diff(logits, answer_tokens)
    ld = ((patched_logit_diff - flipped_logit_diff) / (clean_logit_diff  - flipped_logit_diff))
    if return_tensor:
        return ld
    else:
        return ld.item()


def logit_diff_noising(
        logits: Float[Tensor, "batch seq d_vocab"],
        clean_logit_diff: float,
        corrupted_logit_diff: float,
        answer_tokens: Float[Tensor, "batch n_pairs 2"],
        return_tensor: bool = False,
    ) -> float:
        '''
        We calibrate this so that the value is 0 when performance isn't harmed (i.e. same as IOI dataset),
        and -1 when performance has been destroyed (i.e. is same as ABC dataset).
        '''
        patched_logit_diff = get_logit_diff(logits, answer_tokens)
        ld = ((patched_logit_diff - clean_logit_diff) / (clean_logit_diff - corrupted_logit_diff))

        if return_tensor:
            return ld
        else:
            return ld.item()
        
import torch
from torch.nn.utils.rnn import pad_sequence

BATCH_SIZE = 1 # adjust based on your memory

all_results = []
clean_logit_diffs = []
corrupt_logit_diffs = []

def _to_cpu_detached(x):
    """Recursively move tensors to CPU and detach (handles tensors, lists, tuples, dicts)."""
    if torch.is_tensor(x):
        return x.detach().to("cpu")
    if isinstance(x, dict):
        return {k: _to_cpu_detached(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        t = [_to_cpu_detached(v) for v in x]
        return type(x)(t)
    return x


#for i in tqdm(range(0, len(prompts), BATCH_SIZE)):
for i in tqdm(range(0, len(prompts), BATCH_SIZE)):
    model.reset_hooks(including_permanent=True)
    batch = prompts[i : i + BATCH_SIZE]

    clean_rows = [p["clean_prompt"].squeeze(0) for p in batch]
    corrupted_rows = [p["corr_prompt"].squeeze(0)  for p in batch]

    # print(batch[0]["clean_input"])
    # print(batch[0]["corr_input"])
    # print(batch[0]["answers_input_list"])

    pad_id = getattr(model.tokenizer, "pad_token_id", model.tokenizer.eos_token_id)
    clean_tokens = pad_sequence(clean_rows, batch_first=True, padding_value=pad_id).to(device)
    corrupted_tokens = pad_sequence(corrupted_rows, batch_first=True, padding_value=pad_id).to(device)

    if clean_tokens.shape[1] != corrupted_tokens.shape[1]:
        print("Skipping batch due to different lengths of clean and corrupted tokens")
        continue

    with torch.no_grad():
        clean_logits, clean_cache = model.run_with_cache(clean_tokens, return_type="logits")
    with torch.no_grad():
        corr_logits, corr_cache = model.run_with_cache(corrupted_tokens, return_type="logits")
        del corr_cache

    answer_tokens = torch.stack([
    torch.stack([t.squeeze() for t in p["answers_list"]])  # [num_answers, 2]
        for p in batch
    ])

    clean_logit_diff = get_logit_diff(clean_logits, answer_tokens)
    corr_logit_diff = get_logit_diff(corr_logits, answer_tokens)

    del clean_logits, corr_logits
    torch.cuda.empty_cache()

    patching_metric = partial(
        logit_diff_denoising,
        clean_logit_diff=clean_logit_diff,
        flipped_logit_diff=corr_logit_diff,
        answer_tokens=answer_tokens,
        return_tensor=True,
    )

    with torch.inference_mode():
        results = act_patch(
            model=model,
            orig_input=corrupted_tokens,
            new_cache=clean_cache,
            patching_nodes=IterNode("z"), # iterating over all heads' output in all layers
            patching_metric=patching_metric,
            verbose=True,
    )
    results_cpu = _to_cpu_detached(results)
    results_cpu["z"] = torch.stack(results_cpu["z"]).reshape(model.cfg.n_layers, model.cfg.n_heads)
    all_results.append(results_cpu)

    del results, results_cpu  # results_cpu is on CPU; safe to drop too
    del clean_cache, clean_logit_diff, corr_logit_diff
    del clean_tokens, corrupted_tokens
    torch.cuda.empty_cache()

#assert results.keys() == {"z", "q", "k", "v", "pattern"}

imshow_p(
    torch.stack([d['z'] for d in all_results]).mean(dim=0).unsqueeze(0) * 100,
    facet_col=0,
    facet_labels=["Output (z)"], #["Output", "Query", "Key", "Value", "Pattern"],
    title="Patching output of attention heads (denoising patch clean to corrupted)",
    labels={"x": "Head", "y": "Layer", "color": "Logit diff variation"},
    coloraxis=dict(colorbar_ticksuffix = "%"),
    border=True,
    width=500,
    margin={"r": 100, "l": 100}
)