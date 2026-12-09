# Skill2Act: User-Guided Robot Decision-Making through Constrained State and Action Generation

Skill2Act investigates how users or programmers can guide language-model-based
decision-making through structured specifications embedded in a `SKILLS.md`
document. The project builds on Ctrl-G to apply supported user-defined constraints
during the generation of task-relevant state representations and corresponding
actions.

## Project objective

The objective is to develop and evaluate a framework that connects user-editable
specifications to constraints enforced during generation. The specifications define
state schemas, action templates, and state-dependent behavioural rules. The
framework first generates a state representation under schema constraints, then
uses that generated state and the declared policies to compile constraints for
action generation.

The current prototype is in [`ctrlg-alfworld/`](ctrlg-alfworld/README.md). Its
machine-readable specification is
[`ctrlg-alfworld/templates/SKILLS.md`](ctrlg-alfworld/templates/SKILLS.md).

## Evaluation scope

Evaluation uses **ALFWorld's text-based (TextWorld) environment**, with textual
observations and action commands. The project studies high-level decision-making
relevant to robotics; physical robot deployment, visual perception, and low-level
motion control are outside the current scope.

The evaluation compares prompt-only guidance with constrained state and action
generation using the same task instructions and skill document. It measures
state-schema validity, action-grammar validity, policy adherence and fallback,
action admissibility, task success, latency, and generated tokens.

Constraints enforce supported output formats and rules evaluated against the
generated state. They do not verify that the state matches the environment. Rule
adherence and environment performance are therefore assessed separately. Supported
rules, priority handling, and fallback behaviour are described in the
[prototype documentation](ctrlg-alfworld/README.md#skill-contract).

## Ctrl-G: Logically-constrained LLM inference

### PLaID materials generation

[`ctrlg-plaid/`](ctrlg-plaid/README.md) integrates Skill2Act archive constraints
with PLaID's native crystal format. It provides native, hard-masking, and HMM-guided
arms; polymorph-preserving sketch quotas and a strict composition novelty ablation;
output-only HMM distillation; and Slurm launchers for the existing PLaID/eSEN setup.

The underlying **Ctrl-G** framework was introduced in the paper [_Adaptable Logical Control for Large Language Models_](https://arxiv.org/abs/2406.13892). Ctrl-G combines any production-ready LLM with a Hidden Markov Model (HMM), enabling LLM outputs to adhere to logical constraints represented as deterministic finite automata (DFAs). The original framework documentation follows.

<p align="center">
<img src="https://web.cs.ucla.edu/~hzhang19/files/ctrlg_figures/teaser_figure.png" width="350"/>
</p>

With this codebase, users can impose logical constraints on LLM outputs and implement functionalities including (but not limited to):

- Text infilling: given some text fragments `TEXT_1` `TEXT_2` ... `TEXT_N`, generating infillings at `[INSERT]` for `TEXT_1 [INSERT] TEXT_2 [INSERT] ... [INSERT] TEXT_N`.
- Keyphrase inclusion: generate text using a given set of keyphrases of arbitrary length.
- Length control: generate text consisting of exactly `a` to `b` words, sentences, paragraphs and etc.
- LLM detetoxification: excluding a list of bad words/phrases from LLM generation
- Rhymes: generate text that ends with a word that rhymes with a given word.
- ...


## Installation

We recommend using `conda` for setting up the environment for Ctrl-G.

1. `conda create --name ctrlg python=3.11`
1. `conda activate ctrlg`
1. `conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia`
1. `conda install -c pytorch -c nvidia faiss-gpu=1.8.0` #only required for HMM distillation
1. `pip install transformers==4.41.2 huggingface_hub==0.23.4 sentencepiece protobuf notebook ipywidgets`
1. `pip install -e .` # installing ctrlg locally

## Released checkpoints
For your convenience, we release a variety of LLM checkpoints and their approximating HMMs on [_huggingface_hub_](https://huggingface.co/ctrlg).

```json
[
    {
        "base_model": "ctrlg/gpt2-large_common-gen",
        "hmm_models": [
            "ctrlg/hmm_gpt2-large_common-gen_4096",
            "ctrlg/hmm_gpt2-large_common-gen_32768"
        ],
    },
    {
        "base_model": "ctrlg/tulu2-7b_writing-prompts",
        "hmm_models": [
            "ctrlg/hmm_tulu2-7b_writing-promptss_32768",
        ],
    },
]
```
*More checkpoints coming soon! Stay tuned!*

## LLM inference with Ctrl-G
The following code blocks are extracted from `tutorial_ctrlg.ipynb` and we refer readers to the original notebook for a more details.

### Step 1. Loading the pretrained LLM & HMM
Here we load from `huggingface_hub` the pretrained base model checkpoint `ctrlg/gpt2-large_common-gen` and the corresponding HMM checkpoint `ctrlg/hmm_gpt2-large_common-gen_4096`.

```python
import os
device = 'cuda'
os.environ['CUDA_VISIBLE_DEVICES'] = '0' # set your cuda device
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
import ctrlg
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

BASE_MODEL_PATH = f'ctrlg/gpt2-large_common-gen' # a gpt2-large checkpoint domain adapted to the common-gen corpus
HMM_MODEL_PATH = f'ctrlg/hmm_gpt2-large_common-gen_4096' # alternatively 'ctrlg/hmm_gpt2-large_common-gen_32768' for better quality

base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH).to(device)
base_model.eval()
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
hmm_model = ctrlg.HMM.from_pretrained(HMM_MODEL_PATH).to(device)
```

### Step 2. Specifying logical constraints (as DFAs)

```python
prefix_ids = tokenizer.encode(' on a fine sunny') # generate text starting with ' on a fine sunny'
suffix_ids = tokenizer.encode(' in the park.<|endoftext|>') # generate text ending with ' in the park.<|endoftext|>'
prompt_ids = tokenizer.encode('<|endoftext|> on a fine sunny') # prompt the base model with the '<|endoftext|>' token and the prefix

min_new_tokens = 5
max_new_tokens = 32

vocab_size = hmm_model.vocab_size
eos_token_id = hmm_model.eos_token_id
ac_builder = ctrlg.AhoCorasickBuilder(vocab_size)
word_count_builder = ctrlg.WordCountBuilder(tokenizer, vocab_size)

dfa_graphs = []
# constraint 1: one of [' girl', ' boy', ' girls', ' boys', ' children'] AND one of [' dogs', ' cats', ' dog', ' cat'] have to appear in the GIVEN ORDER.
keyphrases = [[' girl', ' boy', ' girls', ' boys', ' children'],
            [' dogs', ' cats', ' dog', ' cat']]
for keyphrase in keyphrases:
    patterns = [tokenizer.encode(x) for x in keyphrase]
    dfa_graphs.append(ac_builder.build(patterns))
dfa_graphs = [ctrlg.DFA_concatenate(dfa_graphs)] # concatenate the patterns so they appear in the given order

# constraint 2: generate 7 - 12 words
a, b = 7, 12
dfa_graphs.append(word_count_builder.build(a, b))

dfa_graph = ctrlg.DFA_prod(dfa_graphs, mode='intersection') # logical and
dfa_model = ctrlg.DFAModel(dfa_graph, vocab_size).to(device) # compile for GPU inference
```

### Step 3. Constrained LLM inference

```python
# initialze the constraints logits processor & pre-computes conditional probabilities
constraint_logits_processor = ctrlg.ConstraintLogitsProcessor(
    hmm_model, dfa_model,
    min_new_tokens, max_new_tokens,
    prompt_ids, prefix_ids=prefix_ids, suffix_ids=suffix_ids)


# set the hmm_batch_size depending on the resource available;
beam_size = 16
constraint_logits_processor.hmm_batch_size = beam_size

# generate with beam search
input_ids = torch.tensor([prompt_ids], device=device)
outputs = base_model.generate(
        input_ids=input_ids, do_sample=False,
        num_beams=beam_size, num_return_sequences=beam_size,
        min_new_tokens=min_new_tokens, max_new_tokens=max_new_tokens,
        logits_processor=LogitsProcessorList([constraint_logits_processor]),
        pad_token_id=tokenizer.eos_token_id,
    )
```

### Step 4. Extract & rank outputs via the base model.

```python
# extract the generated ids;
generated_ids = ctrlg.extract_generated_ids(outputs.tolist(), prompt_ids, suffix_ids, eos_token_id)

# rank the generated ids by the base_model probability
generated_ids = ctrlg.rank_generated_ids(base_model, generated_ids, prompt_ids, suffix_ids)

# print top 10 outputs
for idx, generated in enumerate(generated_ids[:10]):
    print(f'{idx}. ' + tokenizer.decode(prefix_ids, skip_special_tokens=True) + \
          '\033[1m' + tokenizer.decode(generated, skip_special_tokens=True) + '\033[0m' + \
          tokenizer.decode(suffix_ids, skip_special_tokens=True))
```


## [_A user interface for interactive text editing_](https://billkunghappy.github.io/Ctrl-G/)
<div style="text-align:center">
<img src="https://web.cs.ucla.edu/~hzhang19/files/ctrlg_figures/ctrlg_ui.png"/>
</div>

## HMM distillation for Ctrl-G

We refer readers to `distillation/tutorial_distillation.ipynb` for a tutorial on HMM distillation, i.e., given an LLM where we can sample from, train an HMM as its approximation.

### Faster distillation with vLLM (text & vision-language models)

`distillation_vllm/` provides a drop-in alternative that samples base-model outputs through a [vLLM](https://github.com/vllm-project/vllm) server (~10× faster) and additionally supports distilling HMMs from **vision-language models**. See [`distillation_vllm/README.md`](distillation_vllm/README.md) and the tutorials [`distillation_vllm/train_hmm.ipynb`](distillation_vllm/train_hmm.ipynb) (text) and [`distillation_vllm/train_hmm_for_vlm.ipynb`](distillation_vllm/train_hmm_for_vlm.ipynb) (vision-language).
