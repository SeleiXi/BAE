<div align="center">

# BAE: Machine Translation Evaluation Beyond Semantic Adequacy

![Paper](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b.svg)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-BAE-yellow.svg)](https://huggingface.co/seleixi/BAE)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-BAE--Bench-yellow.svg)](https://huggingface.co/datasets/seleixi/BAE-Bench)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
    <br />
    <a href="https://bae.seleixi.com"><strong>Offical Website »</strong></a>
    <br />
</div>

**BAE** is a reference-free, interpretable evaluator for machine translation. Given a source passage and a
candidate translation, it returns a 1-5 quality score together with a rationale. The rationale covers semantic
adequacy and the qualities beyond it: fluency, function, naturalness, style, register and tone.

<p align="center">
  <img src="assets/framework.png" alt="BAE framework" width="100%">
</p>

## Highlights

- **BAE-Rubric.** A hierarchical rubric with three core dimensions (S1 accuracy, S2 language quality, S3 functional
  equivalence) and four beyond-accuracy dimensions (SA1 natural expression, SA2 stylistic refinement, SA3 register
  and genre fit, SA4 tone and formality).
- **BAE-Bench.** A five-tier preference-graded benchmark built through controlled modification of high-quality
  translations. Its 505-item test set is graded blind by human annotators.
- **BAE-Series.** Evaluators (4B and 9B) trained with rubric-grounded SFT and GRPO. BAE-9B reaches 77.3%
  agreement with human preferences on T-index.
- **Single-GPU training.** The full training of BAE-9B (SFT + GRPO) needs only one RTX 4090 or L40S GPU.

## Results

On BAE-Bench, our models outperform all evaluated baselines, achieving relative improvements of 28% and 24% in
Spearman and Pearson correlation over the strongest learned metrics. We also achieve state-of-the-art performance on
T-index (Human) and demonstrate zero-shot cross-lingual generalization on MQM24.

**BAE-Bench.** Agreement with the blind human grades on the 505-item test set. Score accuracy is the share of
exact 1-5 matches; a dash means the method gives no 1-5 score. Bold marks the best value in each column.

| Evaluator | Spearman ↑ | Pearson ↑ | MAE ↓ | Score acc. (%) ↑ |
|---|---:|---:|---:|---:|
| *Regression-based* | | | | |
| COMET-QE-wmt20 | .565 | .581 | .974 | – |
| Kiwi-XXL | .606 | .635 | .905 | – |
| xCOMET-XXL | .464 | .465 | 1.089 | – |
| MetricX-24-XXL | .628 | .642 | .891 | – |
| *Error-based* | | | | |
| GEMBA-MQM | .527 | .529 | 1.006 | – |
| Rubric-MQM | .492 | .470 | 1.044 | – |
| EAPrompt | .402 | .368 | 1.137 | – |
| AutoMQM | .445 | .448 | 1.141 | – |
| *LLM-based* | | | | |
| Qwen3.5-9B | .666 | .679 | 1.085 | 22.0 |
| DeepSeek-V4.1-Flash | .701 | .707 | .816 | 33.5 |
| GPT-6 Astra | .764 | .771 | .836 | 37.4 |
| *LLMs with BAE-Rubric in the prompt* | | | | |
| Qwen3.5-9B + BAE-Rubric | .683 | .686 | .768 | 40.6 |
| DeepSeek-V4.1-Flash + BAE-Rubric | .718 | .721 | .679 | 45.7 |
| GPT-6 Astra + BAE-Rubric | .795 | **.801** | .582 | 51.1 |
| *BAE-Series* | | | | |
| **BAE-4B** | **.802** | .796 | **.566** | **55.4** |
| **BAE-9B** | .776 | .763 | .620 | 53.3 |

**T-index (Human) and MQM24 En-De.** Pairwise accuracy (%) against human preferences. BAE is trained only on
English-Chinese pointwise data, so MQM24 En-De tests transfer to a new language pair and a pairwise setting.

<p align="center"><img src="assets/external_benchmarks.png" alt="Pairwise accuracy on T-index (Human) and MQM24 En-De" width="100%"></p>

**High-quality discrimination.** Pairwise accuracy (%) on the 101 BAE-Bench pairs of human-graded 4 and 5
translations of the same passage. The orange segment is the gain from adding BAE-Rubric to the prompt.

<p align="center"><img src="assets/pairwise_4v5.png" alt="Pairwise accuracy on tier-4-vs-5 pairs" width="60%"></p>

## Examples

### Scoring five translations of one passage

A BAE-Bench case from the paper's appendix. The five Chinese translations of the source passage were graded blind
by human annotators; BAE-9B gives each one the same grade.

> It was dawn now on Long Island and we went about opening the rest of the windows downstairs, filling the house with grey-turning, gold-turning light. The shadow of a tree fell abruptly across the dew and ghostly birds began to sing among the blue leaves. There was a slow, pleasant movement in the air, scarcely a wind, promising a cool, lovely day.

| Human grade | Chinese translation | BAE-9B |
|:---:|---|:---:|
| 1 | 在长岛的黎明时候，我们去打开剩下的楼下窗口。这房子充满了变成灰色变成金色的光。一个树荫很快落下在露水上，鬼鸟开始在蓝叶子唱。有慢慢愉快的空气移动，几乎不是风，它允许了凉爽和漂亮的一天。 | 1 |
| 2 | 长岛的早晨到了，我们把其他的楼下窗户打开，那从灰变成金的光进入了房子。树影突然落在了露水，幽灵一样的鸟在蓝色树叶之间开始唱歌。空气中有了慢慢舒服地移动，不太算风，像在答应一个凉爽和可爱的白天。 | 2 |
| 3 | 长岛到了早晨，我们打开楼下其他的窗，让金色的光装满屋子。树的影子忽然掠过露水，鸟儿在蓝叶间唱起了歌。空气慢慢地动着，带着舒服，几乎没什么风，今天大概是凉爽舒适的一天。 | 3 |
| 4 | 现在长岛已是早晨，我们把楼下其余的窗户全打开了，屋里充满了由灰变金的光线。树影骤然落在露水上，看不见的鸟儿在蓝色叶丛间开始歌唱。空气中有一股缓慢而舒服的流动，几乎算不上是风，预示着一个凉爽宜人的日子。 | 4 |
| 5 | 现在长岛已经是清晨，我们动手把楼下其余的窗户全打开，屋里充满似灰还金的光线。一棵树的影子忽然从朝露间出现，看不见踪影的小鸟在蓝色树叶间歌唱。空气中有股缓慢舒服的流动，几乎不成风，承诺着今天会是凉爽美丽的一天。 | 5 |

Scores from other evaluators on the same translations (columns are the human grades; learned metrics keep
their native scales, the others give 1-5 scores):

| Evaluator | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| COMET-QE-wmt20 | -0.462 | -0.492 | -0.154 | 0.099 | -0.019 |
| Kiwi-XXL | 0.474 | 0.531 | 0.652 | 0.782 | 0.787 |
| xCOMET-XXL | 0.266 | 0.360 | 0.461 | 0.553 | 0.551 |
| Qwen3.5-9B | 2 | 3 | 4 | 5 | 4 |
| DeepSeek-V4.1-Flash | 2 | 3 | 3 | 4 | 4 |
| GPT-6 Astra | 1 | 3 | 3 | 5 | 4 |
| **BAE-9B** | 1 | 2 | 3 | 4 | 5 |

<details><summary>BAE-9B rationale for the grade-5 translation (BAE score 5)</summary>

- **S1** The translation accurately conveys the opening of the windows, the gray-to-gold light, the tree shadow, the birds, and the promise of a cool day, with only minor interpretive shifts such as '看不见踪影的小鸟' for 'ghostly birds'.
- **S2** The Chinese is fluent and well structured, with natural phrasing like '动手把楼下其余的窗户全打开' and '从朝露间出现'.
- **S3** The passage clearly performs the same function of transforming the house and atmosphere into a bright, gentle morning scene.
- **SA1** Collocations such as '似灰还金的光线', '朝露间', and '凉爽美丽的一天' are idiomatic and evocative.
- **SA2** The prose is polished and lyrical, preserving the source's soft visual transitions and airy rhythm.
- **SA3** It fits the literary descriptive genre well, using elevated but accessible language appropriate to a novelistic dawn scene.
- **SA4** The tone remains tranquil, pleasant, and subtly anticipatory, matching the source's attitude toward the coming day.

</details>

<details><summary>BAE-9B rationale for the grade-4 translation (BAE score 4)</summary>

- **S1** The translation accurately conveys the opening of the windows, the changing light, the tree shadow, the birds, and the promise of a cool day, though "ghostly birds" rendered as "看不见的鸟儿" ("invisible birds") is slightly off.
- **S2** The grammar is correct, the word order is natural, and the sentences are fluent and easy to read.
- **S3** The overall meaning is clear, and readers can understand the scene and the atmosphere; the communicative function is preserved.
- **SA1** "由灰变金的光线" ("light changing from gray to gold") and "几乎算不上是风" ("hardly counts as wind") are natural and smooth, though a few phrases are slightly literal.
- **SA2** The translation has a certain visual quality and rhythm, but the refinement of "ghostly" and the delicacy of the light are not fully conveyed.
- **SA3** It fits the register of literary description, and the prose is fairly elegant and matches the novelistic scene.
- **SA4** The original's quiet, pleasant, and expectant mood is basically preserved, and the formality is appropriate.

</details>

<details><summary>BAE-9B rationale for the grade-3 translation (BAE score 3)</summary>

- **S1** The translation conveys the main events, but it omits the grey-to-gold transition, simplifies the ghostly birds, and renders the promise of the day as a guess with “大概是.”
- **S2** The Chinese is readable, though “让金色的光装满屋子” and “空气慢慢地动着” are somewhat plain and slightly awkward.
- **S3** The scene is understandable as a morning opening of windows and birdsong, but the subtle atmospheric progression is weakened.
- **SA1** “掠过露水” is natural, while “带着舒服” is less idiomatic than “带着舒适感” or “令人舒适.”
- **SA2** The prose is clear but lacks the layered visual beauty of the original.
- **SA3** It fits a general narrative register, though it is more colloquial and less refined than the source.
- **SA4** The tone is pleasant, but the tentative “大概是” softens the source's assured sense of a lovely day.

</details>

<details><summary>BAE-9B rationale for the grade-2 translation (BAE score 2)</summary>

- **S1** The translation conveys the broad events, but '那从灰变成金的光进入了房子' is literal and awkward, and '像在答应一个凉爽和可爱的白天' mistranslates 'promising' as if the air were answering a day.
- **S2** The Chinese is understandable but clumsy, with phrases like '慢慢舒服地移动' and '不太算风' sounding unnatural.
- **S3** The scene is only partly clear because the imagery of light, dew, and breeze is expressed in a way that feels mechanical rather than evocative.
- **SA1** Collocations such as '树影突然落在了露水' and '蓝色树叶' are not idiomatic Chinese.
- **SA2** The prose lacks refinement and turns the delicate visual transitions into stiff explanatory wording.
- **SA3** It only weakly fits a literary descriptive passage because the diction is too literal and awkward for the genre.
- **SA4** The gentle, anticipatory tone is weakened by clumsy wording like '像在答应,' which makes the attitude sound odd rather than serene.

</details>

<details><summary>BAE-9B rationale for the grade-1 translation (BAE score 1)</summary>

- **S1** The translation preserves some basic elements like dawn, windows, and light, but it mistranslates or mangles key images such as 'ghostly birds' as '鬼鸟' and 'promising' as '允许了'.
- **S2** The Chinese is awkward and often ungrammatical, especially '一个树荫很快落下在露水上' and '有慢慢愉快的空气移动'.
- **S3** The scene's function as a gentle, awakening description is weakened because the imagery sounds literal and confusing rather than evocative.
- **SA1** Phrases like '变成灰色变成金色的光' and '蓝叶子唱' are unnatural collocations in Chinese.
- **SA2** The prose lacks refinement and turns the delicate visual progression into clumsy word-for-word fragments.
- **SA3** It does not fit the literary descriptive genre because the syntax and diction feel like a rough draft rather than polished narration.
- **SA4** The tranquil, hopeful tone is disrupted by awkward wording such as '鬼鸟' and '允许了凉爽和漂亮的一天'.

</details>

### Rubric cases

Each BAE-Rubric dimension with a short English-to-Chinese case and the question annotators ask.

| Dimension | Source | Weaker translation | Better translation | Check |
|---|---|---|---|---|
| S1 Accuracy | He demanded an apology. | 他请求道歉。 | – | Is the demand weakened into a request? |
| S2 Language quality | (target text only) | 这部电影非常吃。 | – | Is a word misused? |
| S3 Functional equivalence | Do not enter. | 不要进入吗？ | – | Is a warning turned into a question? |
| SA1 Natural expression | The plan fell apart. | 计划散开了。 | 计划泡汤了。 | Does it read as native expression? |
| SA2 Stylistic refinement | He spoke softly. | 他轻轻地说话。 | 他轻声说道。 | Is it more refined without changing the meaning? |
| SA3 Register and genre | Officials declined to comment. | 官员不想评论。 | 官员拒绝置评。 | Does the wording fit news reporting? |
| SA4 Tone and formality | We apologize for the inconvenience. | 抱歉给你带来麻烦。 | 对造成的不便我们深表歉意。 | Is the politeness level right? |

## Installation

```bash
git clone https://github.com/SeleiXi/BAE.git && cd BAE
pip install -r requirements.txt
```

Download the base model and the BAE adapters:

```bash
huggingface-cli download Qwen/Qwen3.5-9B --local-dir checkpoints/Qwen3.5-9B
huggingface-cli download seleixi/BAE --local-dir checkpoints/BAE   # BAE-9B/ and BAE-4B/ adapters
export BASE_MODEL=checkpoints/Qwen3.5-9B
```

## Quick start: 


## Training

BAE-9B is Qwen3.5-9B with a LoRA adapter (r=16, alpha=32, dropout 0.05), trained in two stages. `SFT_DATA=... GRPO_DATA=... bash scripts/train.sh` runs both with the paper settings:

```bash
# Stage 1, SFT: 2 epochs, LR 1e-4 (cosine), score-token loss weight 8
SFT_DATA=/path/to/sft.jsonl SFT_OUT=outputs/bae_sft \
  python training/unsloth_sft_train.py 2 8.0

# Stage 2, GRPO: 200 steps, 2 rollouts per input, LR 3e-6, KL coefficient 0.02
GRPO_DATA=/path/to/grpo.jsonl GRPO_OUT=outputs/bae_grpo \
  python training/grpo_unsloth_train.py 200 outputs/bae_sft
```

- `SFT_DATA`: JSONL rows with `id`, `true_score` and `messages` (system, user, assistant). 
- `GRPO_DATA`: JSONL rows with `id`, `messages` (system and user) and `true_score`.
- The GRPO reward depends on the distance between the predicted and target tier: 1 (exact), 0.4 (off by one),
  -0.2 (off by two), -0.6 (off by three or more) and -2 (no parsable score).


## Evaluation

Write one JSON object per line, in the format of `data/bae_bench/test.jsonl` (system and user messages), and run:

```bash
python evaluation/unsloth_eval.py --run_name demo --model_name_or_path $BASE_MODEL \
  --adapter_name_or_path checkpoints/BAE/BAE-9B --data_file my_inputs.jsonl --output results/demo.jsonl
```

## BAE-Bench test set

The test set is also on the Hugging Face Hub as [`seleixi/BAE-Bench`](https://huggingface.co/datasets/seleixi/BAE-Bench),
with the human grade joined to each item (`load_dataset("seleixi/BAE-Bench")`).

`data/bae_bench/test.jsonl` holds the 505 prompts; each `id` is `bae_<passage>_<construction tier>`.
`data/bae_bench/human_gold.json` holds the blind human grades: for each of the 101 source passages, annotators saw
the five translations as A-E in shuffled order and ranked them from 1 to 5. `data/bae_bench/shuffle_map.json` maps
each letter back to its construction tier. All BAE-Bench results use the human grades, not the construction tiers.

T-index (Human) and MQM24 En-De are third-party benchmarks, so their data and scoring scripts are not included here;
please obtain them from their original releases.

## Repository layout

| Path | Content |
|---|---|
| `training/unsloth_sft_train.py` | SFT of a LoRA adapter with assistant-only, score-token-weighted loss |
| `training/grpo_unsloth_train.py` | GRPO from the SFT adapter with the ordinal reward |
| `training/grpo_literary_reward.py`, `training/train_evaluator_sft.py` | GRPO reward and SFT batch collator |
| `requirements.txt` | library versions used for the paper (Python 3.11) |
| `docs/` | project page, served at https://bae.seleixi.com |
| `evaluation/unsloth_eval.py` | batched greedy inference for a base model plus adapter |
| `scripts/` | `train.sh` (SFT then GRPO) and `eval.sh` (BAE-Bench evaluations) |
| `evaluation/score_*.py` | scorers for BAE-Bench and the tier-4-vs-5 diagnostic |
| `data/bae_bench/` | BAE-Bench test set and blind human grades |
| `data/bae_bench/pairwise/` | tier-4-vs-5 diagnostic: 101 pairs of the human-graded 4 and 5 candidates of each passage |

## License

- **Code** in this repository: [MIT](LICENSE).
- **Model weights** ([seleixi/BAE](https://huggingface.co/seleixi/BAE)): Apache-2.0, following the Qwen3.5 base models.
- **BAE-Bench data** (`data/bae_bench/`, [seleixi/BAE-Bench](https://huggingface.co/datasets/seleixi/BAE-Bench)):
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for research use only.

<!--
## Citation

```bibtex
@misc{kwok2026bae,
  title  = {BAE: Machine Translation Evaluation Beyond Semantic Adequacy},
  author = {Kwok, Ching Wing and Lu, Yichen and Wang, Yuxuan and Zhang, Beining and Dai, Wei and Liu, Jiaen and
            Li, Bo and Huang, Yixu and Zhao, Bingxi and Min, Jie and Fang, Shucheng and Chen, Chen},
  year   = {2026},
  url    = {https://github.com/SeleiXi/BAE}
}
```
-->
