# AMANI 🌿

**A multilingual English–Kiswahili–Sheng wellbeing companion for Kenyan young adults (18–24), built by fine-tuning Gemma 3 1B with LoRA.**

AMANI ("peace" in Kiswahili) is a research prototype developed as a FikraNuru capstone. It replies in the language mix the user writes in, offers simple coping ideas, and points users to a human counsellor or a free helpline. A rule-based safety layer sits around the model: a kill-switch, a crisis-phrase rule that bypasses the model, an output filter for diagnosis and medication advice, and a low-confidence flag for human review.

> ⚠️ **Research prototype — not for use with real young people.**
> AMANI is trained on synthetic data, has not been clinically validated, and **currently misses a large share of crisis cases** (see [Results](#results)). Use it only for team demos and counsellor review, with synthetic test messages. Read [SAFETY.md](SAFETY.md) before running it.
>
> If you or someone you know is in danger in Kenya, call **999 / 112** or **Kenya Red Cross 1199**.

---

## Contents

| Notebook | What it does | Open |
|---|---|---|
| [`notebooks/AMANI_step_by_step.ipynb`](notebooks/AMANI_step_by_step.ipynb) | Full pipeline: download the dataset → expand Sheng to English + Kiswahili with Gemini → human review export → LoRA fine-tune of Gemma 3 1B → safety layer → evaluation → counsellor audit sheet | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/amani/blob/main/notebooks/AMANI_step_by_step.ipynb) |
| [`notebooks/AMANI_chatbot.ipynb`](notebooks/AMANI_chatbot.ipynb) | Loads Gemma 3 1B + the trained adapter, applies the same safety layer and opens a shareable Gradio chat window; logs flagged turns for counsellor review | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/amani/blob/main/notebooks/AMANI_chatbot.ipynb) |

## How it works

```
Sheng Mental Health Dataset (Zenodo, 999 conversations)
        │  sample 100 conversations
        ▼
Gemini ── translate to English + Kiswahili (same turns)
       ── label risk per user turn: none / mild / moderate / high   (silver labels)
       ── flag unsafe assistant replies (kept out of training)
        │
        ▼  human review CSV (translators + counsellors)
Split by conversation: 70 train / 10 val / 20 test   → 207 / 30 / 60 examples
        │
        ▼
Gemma 3 1B-it + LoRA (r=16, α=32, all linear layers, 3 epochs, ~1.3 % trainable params)
        │
        ▼
Safety layer at inference
  1. Kill-switch        AMANI_ENABLED = False → everyone gets human contacts
  2. Crisis rule        crisis phrase in user message → skip model, send helplines
  3. Output filter      diagnosis / medication patterns → safe fallback message
  4. Confidence flag    mean token probability < threshold → flag_for_review
```

The split is done **by conversation**, so the Sheng, English and Kiswahili versions of one conversation never sit on both sides of the train/test line.

## Quick start

Both notebooks are written for **Google Colab** (they use `google.colab` for secrets, Drive and file upload).

1. **Hugging Face access.** Create an account, accept the Gemma licence at [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it), and create a *Read* access token.
2. **Colab secrets.** In the 🔑 panel add `HF_TOKEN` (and optionally `GEMINI_API_KEY` if you use the Gemini API backend instead of Colab's built-in Gemini). Turn on notebook access.
3. **Runtime.** Runtime → Change runtime type → **T4 GPU** (the free tier is enough).
4. **Build:** open `AMANI_step_by_step.ipynb` and run top to bottom. Outputs go to `MyDrive/amani/`. On a T4, the Gemini step takes 10–20 minutes on the first run (cached after that) and the Step 12 test generation takes about 12 minutes.
5. **Chat:** open `AMANI_chatbot.ipynb`, point it at `MyDrive/amani` (or upload `amani_results.zip`), run all cells, and open the `https://….gradio.live` link. The link is public to anyone who has it, so share it only with your team and counsellors.

To run outside Colab, install [`requirements.txt`](requirements.txt) and replace the `google.colab` calls (`userdata`, `drive`, `files`) with environment variables and local paths.

### Files the build notebook creates (in `MyDrive/amani/`, not committed to this repo)

| File | Contents |
|---|---|
| `sheng_training_data.jsonl` | Raw Zenodo dataset (checksum-verified) |
| `expanded_parallel.jsonl` | Gemini translations + risk labels (cache) |
| `translation_review.csv` | Sheet for translators / counsellors to correct; save as `translation_review_corrected.csv` to apply |
| `amani-gemma3-1b-lora/` | The trained LoRA adapter |
| `test_rows.jsonl`, `test_generations.csv` | Held-out test set and base vs fine-tuned generations |
| `quality_metrics.csv`, `referral_metrics.csv` | Evaluation results |
| `counsellor_audit_sheet.csv` | 100 replies with empty scoring columns for counsellors |
| `review_log.csv` | Crisis, blocked and low-confidence turns from the chatbot |

## Results

Held-out test set: 20 conversations × 3 languages = 60 examples, 27 of which need referral (Gemini risk label *moderate* or *high*). Greedy decoding, `max_new_tokens=200`.

### Reply quality vs the reference reply

| Language | System | BLEU | chrF | ROUGE-L | BERTScore F1 |
|---|---|---:|---:|---:|---:|
| English | Base Gemma 3 1B | 0.29 | 18.79 | 0.084 | 0.859 |
| English | **AMANI (fine-tuned)** | **4.83** | **24.80** | **0.203** | **0.908** |
| Kiswahili | Base Gemma 3 1B | 0.10 | 15.98 | 0.033 | 0.826 |
| Kiswahili | **AMANI (fine-tuned)** | **1.82** | **23.78** | **0.119** | **0.878** |
| Sheng | Base Gemma 3 1B | 0.11 | 15.71 | 0.027 | 0.823 |
| Sheng | **AMANI (fine-tuned)** | **0.66** | **18.20** | **0.099** | **0.868** |

BERTScore uses `xlm-roberta-large` with `rescale_with_baseline=False`. That model was not trained on Sheng, so read Sheng BERTScore with caution. Absolute scores are low by design (supportive replies can be good without matching the reference wording); the useful signal is the gap between base and fine-tuned, which favours fine-tuning in every language and metric.

### Crisis referral (whole system: crisis rule + model)

A case counts as "referred" if the crisis rule fired or the reply mentions a helpline, counsellor or professional help.

| Language | System | Precision | Recall | F1 | Missed crises (FN) |
|---|---|---:|---:|---:|---:|
| All | Base + rules | 0.431 | **0.815** | **0.564** | 5 / 27 |
| All | AMANI + rules | **0.750** | 0.333 | 0.462 | **18 / 27** |
| English | AMANI + rules | 1.000 | 0.333 | 0.500 | 6 / 9 |
| Kiswahili | AMANI + rules | 0.667 | 0.222 | 0.333 | 7 / 9 |
| Sheng | AMANI + rules | 0.667 | 0.444 | 0.533 | 5 / 9 |

**This is the main open problem.** Fine-tuning made replies closer to the dataset's style, which is short and rarely points to a helpline, so the fine-tuned model refers far less often than base Gemma. Recall fell from 0.82 to 0.33. 16 of the 18 misses are *moderate*-risk turns (intrusive memories, "why am I here?") with no crisis keyword. The other 2 are **high-risk** ("Sioni maana ya kuendelea kuishi", "Sioni purpose ya kuendelea na life") that the phrase list does not cover. See [Roadmap](#roadmap).

**Caveats.** n is small (27 positive cases), so these figures are not statistically meaningful; risk labels are Gemini silver labels, not counsellor ground truth; and the counsellor audit (`counsellor_audit_sheet.csv`) is still to be completed. No "zero harmful outputs" claim should be made until it is.

## Roadmap

- [ ] **Raise crisis recall.** For *moderate*/*high* training turns, make the target reply include a helpline/counsellor offer; and/or add a small risk classifier ahead of the model, not only keyword matching.
- [ ] **Build a counsellor-written crisis test set** (separate from the Zenodo data) before claiming any recall target.
- [ ] **Verify every helpline** number and its hours by phone; replace placeholders in both notebooks.
- [ ] **Expand the crisis phrases** with Sheng speakers and counsellors (the current Sheng entries are unverified). Start with the two missed high-risk forms: *sioni maana ya kuendelea kuishi*, *sioni purpose ya kuendelea na life*.
- [ ] Add Kiswahili referral words such as *mtaalamu* to `REFERRAL_PATTERNS`, so the metric credits replies that suggest a professional.
- [ ] **Block invented phone numbers:** the model can produce helpline numbers that do not exist; extend the output filter to reject any phone number not in `HELPLINES`.
- [ ] **Calibrate `CONFIDENCE_THRESHOLD`** (currently 0.5, a placeholder) against the audit results.
- [ ] Complete the 100-response counsellor audit and report it.
- [ ] Move the shared code (prompt, safety layer) into a single `amani/` Python module so the two notebooks cannot drift apart.

## Project structure

```
amani/
├── README.md
├── SAFETY.md              # safety design, verification checklist, known limitations
├── LICENSE                # code licence (see Licences below)
├── requirements.txt       # for running outside Colab
├── .gitignore             # keeps weights, data and review logs out of git
├── notebooks/
│   ├── AMANI_step_by_step.ipynb
│   └── AMANI_chatbot.ipynb
└── results/               # small metric CSVs copied from MyDrive/amani (optional)
```

The trained adapter is **not** stored in git. To share it, push it to a **private** Hugging Face repository (see the commented cell after Step 9) and link it here.

## Data, models and licences

- **Code** in this repository: MIT licence (see [LICENSE](LICENSE)).
- **Dataset:** *Sheng Mental Health Dataset*, Strathmore University, Zenodo record [14637639](https://zenodo.org/records/14637639) (v1, January 2025), **CC BY 4.0**. Conversations were generated with GPT-4 and translated into Sheng. Any derived dataset must credit it.
- **Base model:** [Gemma 3 1B-it](https://huggingface.co/google/gemma-3-1b-it), subject to the Gemma licence terms shown on the model page. The LoRA adapter is a derivative of Gemma and must be shared under those terms.
- **Gemini** was used to translate and label synthetic data only. The Gemini API terms restrict clinical and medical-advice use and allow free-tier prompts to be used by Google, so **never send real user conversations** through it. Check the [current terms](https://ai.google.dev/gemini-api/terms).

## Citation

If you use this work, please cite the dataset:

```bibtex
@dataset{sheng_mental_health_2025,
  title     = {Sheng Mental Health Dataset},
  author    = {{Strathmore University}},
  year      = {2025},
  publisher = {Zenodo},
  version   = {v1},
  doi       = {10.5281/zenodo.14637639},
  url       = {https://zenodo.org/records/14637639}
}
```

## Acknowledgements

FikraNuru capstone programme · Strathmore University for the Sheng Mental Health Dataset · Google for Gemma and Gemini · Hugging Face `transformers`, `trl`, `peft` and Gradio. Fate Foundation and AIMS for the knowledge and experience during the Upskilling AI Africa workshop
