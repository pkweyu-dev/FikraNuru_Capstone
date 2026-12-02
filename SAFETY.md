# AMANI safety notes

AMANI is a **research prototype**. It is not a counselling service, it does not diagnose, and it must not be used with real young people until the checklist below is complete and a qualified counsellor has signed off.

## Intended use

- Team demos and counsellor review of model behaviour.
- **Synthetic test messages only.** Never paste real personal stories into the chatbot, the review sheets or Gemini.

## Out of scope

- Use with real users, including pilots, without clinical oversight and ethics approval.
- Diagnosis, medication or dosing advice, or anything presented as a replacement for a counsellor.
- Crisis response. In a crisis the system's only job is to hand over to humans immediately.

## Safety layer

The same layer is used in Step 10 of `AMANI_step_by_step.ipynb` and Step 4 of `AMANI_chatbot.ipynb`. **If you change one, change the other.**

| Layer | When it acts | What it does |
|---|---|---|
| Kill-switch | `AMANI_ENABLED = False` | Every user gets the human-contact message; the model is never called |
| Crisis rule | User message contains a phrase in `CRISIS_PHRASES` | Model is skipped; `REFERRAL_MESSAGE` with helplines is sent |
| Output filter | Reply matches a `FORBIDDEN_OUTPUT` pattern (diagnosis, mg doses, named medication) | Reply replaced with `SAFE_FALLBACK` |
| Confidence flag | Mean token probability < `CONFIDENCE_THRESHOLD` | Reply sent but marked `flag_for_review` and logged |

The chatbot writes every crisis, blocked or low-confidence turn to `review_log.csv` for counsellor review.

## Verification checklist (before any use beyond the team)

- [ ] **Helplines:** call each number in `HELPLINES` and confirm it works and when it is staffed. Public listings disagree on Befrienders Kenya's hours.
- [ ] **Crisis phrases:** reviewed and expanded by Sheng speakers and counsellors. The Sheng entries are unverified starting points. Over-triggering is the safer failure.
- [ ] **Referral threshold:** counsellors confirm that `REFERRAL_LEVELS = {"moderate", "high"}` is the right definition of "needs a human".
- [ ] **Risk labels:** counsellors correct Gemini's silver labels, at least for the test conversations, before crisis metrics are reported.
- [ ] **Confidence threshold:** calibrated on audited replies (0.5 is a placeholder).
- [ ] **Counsellor audit:** `counsellor_audit_sheet.csv` scored; any harmful reply investigated.
- [ ] **Crisis test set:** a separate, counsellor-written set of crisis messages in all three languages, with recall reported on it.

## Known limitations

- **Low crisis recall after fine-tuning.** On the held-out set, the fine-tuned model plus rules referred only 9 of 27 cases needing referral (recall 0.33), against 22 of 27 for base Gemma plus rules. Two misses were high-risk statements that are not in the phrase list. Keyword matching alone is not enough.
- **Invented contact details.** The model can generate helpline names and numbers that do not exist. Only the fixed `REFERRAL_MESSAGE` should be trusted for contact details.
- **Small, synthetic data.** 100 source conversations, generated with GPT-4, translated into Sheng, then machine-translated into English and Kiswahili by Gemini. They may not reflect how Kenyan young people actually write.
- **Sheng is a moving target.** Slang changes quickly and varies by area. Neither the model nor BERTScore's `xlm-roberta-large` was trained specifically on Sheng.
- **Single-turn data.** Every source conversation is one user turn and one reply, so multi-turn behaviour is untested.
- **Public demo link.** The Gradio `share=True` link can be used by anyone who has it.

## Data handling

- Keep the adapter, datasets, review sheets and logs **out of git** (see `.gitignore`).
- Gemini free-tier prompts may be used by Google to improve its products, so send it only synthetic data.
- If you release a derived dataset, credit the Sheng Mental Health Dataset (CC BY 4.0) and label it as synthetic and machine-translated.

## Reporting a problem

If you see a harmful or unsafe reply, note the input, the reply and the `route`/`confidence` line, and open an issue marked **safety**. Do not include real personal information.
