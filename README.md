# subtasks_of_language

## Implementations

- **My implementations**
  - `src/activation_patching.py`
  - `src/advanced_path_patching.py`  
  Includes **KL divergence** and **logit diff**.

- **Ready implementation from Curt Tigges** ([repo](https://github.com/curt-tigges/eliciting-latent-sentiment))
  - `trials_from_repos/exploratory_analysis_act_patch`  
  Any of them is fine; includes **teacher forcing** and **logit diff**.

## Notes

- **Batch size** is always `1`.

## Example datasets

1. `pos_cf_datasets/`  
- **Initial task:** predicting the first instance of the tag from the sentence.  
  - Files: `penn_*` and `pos_*`.
  - `pos_dataset_tv.json` & `pos_dataset_simple.json` — simpler sentences.  
  - `penn_pos_dataset_balanced.json` — tagged sentences from Penn Treebank with the same number of instances per label.

- **Alan's task:** predicting the first instance of the tag from the sentence.  
   - `gpt_*` → controlled datasets I created with very short sentences (verb, noun, pronoun only).  
   - In the style of Alan’s task.
   - Other than `exploratory_analysis.ipynb` and `notebooks/advanced_path_patching.ipynb`i others ipynb's include Alan's task.

2. `data/`  
   - `penn_pos_dataset_all.csv` → for `exploratory_analysis.ipynb`. It formats this dataset into my task schema and treats each tagged word as a separate data point, even when they come from the same sentence.

