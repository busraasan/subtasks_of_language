# subtasks_of_language

My implementations:
src/activation_patching.py
src/advanced_path_patching.py
these include kl divergence and logit diff

Switched to ready implementation from Curt Tigges: [repo](https://github.com/curt-tigges/eliciting-latent-sentiment)
trials_from_repos/exploratory_analysis_act_patch
any of them is fine, these include teacher forcing and logit diff

Batch size is always 1

Example datasets: pos_cf_datasets
gpt_* --> controlled datasets I have created with very short sentences, having only verb, noun, pronoun
In the style of Alan's task

My initial task, predicting the first instance of the tag from the sentence.
penn_* and pos_* 

pos_dataset_tv.json & pos_dataset_simple.json: simpler sentences
penn_pos_dataset_balanced.json: tagged sentences from penn treebank, having the same amount instances of each label



