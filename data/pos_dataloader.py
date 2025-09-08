from xml.parsers.expat import model
from .base import BaseDataset
from typing import List, Dict, Any, Optional
import yaml
import spacy
import torch
from src.metrics import first_occurrence
import random

PTB_TO_COARSE = {
    # Nouns
    "NN":"noun","NNS":"noun","NNP":"noun","NNPS":"noun",
    # Verbs (incl. modals as Verb for coarse)
    "VB":"verb","VBD":"verb","VBG":"verb","VBN":"verb","VBP":"verb","VBZ":"verb","MD":"verb",
    # Adjectives
    "JJ":"adjective","JJR":"adjective","JJS":"adjective",
    # Adverbs
    "RB":"adverb","RBR":"adverb","RBS":"adverb","WRB":"adverb",
    # Pronouns
    "PRP":"pronoun","PRP$":"pronoun","WP":"pronoun","WP$":"pronoun",
    # Prepositions / Subordinators
    "IN":"preposition","TO":"preposition",
    # Determiners
    "DT":"determiner","PDT":"determiner","WDT":"determiner",
    # Conjunctions
    "CC":"conjunction",
    # Numbers
    "CD":"number",
    # Particles
    "RP":"particle",
    # Everything else
    "EX":"other","FW":"other","LS":"other","SYM":"other","UH":"other","POS":"other",
    "``":"other","''":"Other",",":"Other",".":"Other",":":"Other","-LRB-":"other","-RRB-":"other"
}

class POSDataset(BaseDataset):

    def __init__(
        self,
        config_path: Optional[str] = None,
        data: Optional[Any] = None,
        null_task: bool = False,
        metric: str = "kl_divergence",
        multitoken: bool = False
    ):
        self.questions = []
        self.cf_questions = []
        self.nlp = spacy.load("en_core_web_sm")
        self.null_task = null_task
        self.multitoken = multitoken
        self.tag_set = ["noun", "pronoun", "verb", "adverb", "adjective", "preposition", "particle", "determiner", "conjunction", "number"]
        self._create_dataset()

    def format_icl(self, item):

        """
        Construct the clean and corrupt prompt with ICL examples for each tag.
        """

        template = """Sentence: "The cat chased the mouse."
        POS tag: noun
        Answer: cat

        Sentence: "She went to the market."
        POS tag: pronoun
        Answer: She

        Sentence: "Birds fly across the sky."
        POS tag: verb
        Answer: fly

        Sentence: "He quickly closed the door."
        POS tag: adverb
        Answer: quickly

        Sentence: "The tall man opened the door."
        POS tag: adjective
        Answer: tall

        Sentence: "She walked under the bridge."
        POS tag: preposition
        Answer: under

        Sentence: {sentence}\nPOS tag: {tag}\nAnswer: """

        item["Sentence"] = item["Sentence"].replace("\"","")
        item["Answer"] = item["Answer"].replace("\"","")
        item["POS tag"] = item["POS tag"].replace("\"","")

        clean_prompt = template.format(sentence=item["Sentence"], tag=item["POS tag"])
        ans_clean = item["Answer"]

        if self.null_task and self.metric == "kl_divergence":
            random_tag = "null"
            ans_corr = item["Answer"]

        elif self.null_task and self.metric == "logit_diff":
            corrupted_answers_list = []
            for t in self.tag_set:
                if t != item["POS tag"]:
                    random_tag = t
                    ans_corr = first_occurrence(item["Sentence"], random_tag, PTB_TO_COARSE)
                    if ans_corr is not None:
                        if ans_corr.shape == torch.Size([1]):
                            corrupted_answers_list.append(ans_corr)
            random_tag = "null"
            ans_corr = corrupted_answers_list

        else:
            while ans_corr == None:
                random_tag = random.choice([t for t in self.tag_set if t != item["POS tag"]])
                ans_corr = first_occurrence(item["Sentence"], random_tag, PTB_TO_COARSE)

        corr_prompt = template.format(sentence=item["Sentence"], tag=random_tag)
        
        return clean_prompt, ans_clean, corr_prompt, ans_corr
    
    def _create_dataset(self):

        for item in self.data:

            clean_prompt, ans_clean, corrupted_prompt, ans_corr = self.format_icl(item)

            # If we are not using the null task we need to evaluate based on one token
            # Otherwise the gold answer for corrupted and clean might differ in length
            if self.metric != "kl_divergence" and self.null_task == False:
                
                if ans_clean.shape != torch.Size([1]) or ans_corr.shape != torch.Size([1]):
                    continue
                
                source_toks = model.to_tokens(clean_prompt, prepend_bos=False).squeeze(-1)
                corr_toks = model.to_tokens(corrupted_prompt, prepend_bos=False).squeeze(-1)

            # If we use logit diff with the null task, we need to use avg. score of all possible
            # tag answers, so our ans_corr becomes a list over them
            elif self.metric == "logit_diff" and self.null_task:

                if ans_clean.shape != torch.Size([1]):
                    continue

                if ans_corr == []:
                    continue

                source_toks = model.to_tokens(clean_prompt, prepend_bos=False).squeeze(-1)
                corr_toks = model.to_tokens(corrupted_prompt, prepend_bos=False).squeeze(-1)

            else:
                # If our metric is KL-div and we allow for multitoken comparison, then we don't need to
                # check if the answer length is 1.
                if self.null_task and self.multitoken and self.metric == "kl_divergence":
                    source_toks = model.to_tokens(clean_prompt+item["Answer"], prepend_bos=False).squeeze(-1)
                    corr_toks = model.to_tokens(corrupted_prompt+item["Answer"], prepend_bos=False).squeeze(-1)
                else:
                    # In any other case, play safe and evaluate based on prompts having one token answer
                    # In this case we compare a random chosen tag and the gold answer tag.
                    # Not a robust eval method.
                    if ans_clean.shape != torch.Size([1]) or ans_corr.shape != torch.Size([1]):
                        continue
                    source_toks = model.to_tokens(clean_prompt, prepend_bos=False).squeeze(-1)
                    corr_toks = model.to_tokens(corrupted_prompt, prepend_bos=False).squeeze(-1)

        if self.metric == "kl_divergence":
            ans_tokens = torch.stack([torch.tensor((ans_clean))]).to(self.device)
        elif self.metric == "logit_diff" and self.null_task == True:
            # Pairwise comparison of the gold tag vs. all other tags.
            ans_tokens_list = []
            for corr in ans_corr:
                ans_tokens = torch.stack([torch.tensor((ans_clean, corr[1]))]).to(self.device)
                ans_tokens_list.append(ans_tokens)
            ans_tokens = ans_tokens_list
        else:
            # For random token vs. gold token
            ans_tokens = torch.stack([torch.tensor((ans_clean, ans_corr))]).to(self.device)

    def to_dataloader(self, model, batch_size: int):
        """Create a PyTorch DataLoader for the dataset."""
        # Implement logic to create a DataLoader
    
    def __getitem__(self, idx):
        """Get a specific example by index.

        Args:
            idx: Index of the example to retrieve

        Returns:
            Tuple of (example, label) for the given index
        """
        return self._examples[idx], self._labels[idx]
        