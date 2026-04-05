# Manually Annotate Trajectories And Models Judge Results

This directory is prepared for manual trajectory inspection plus later model reruns.

Files in this directory:

- `reliability_gold_labels`
  Gold labels obtained through manual annotation of trajectories.
- `reliability_eval_predictions_deepseek.json`
  DeepSeek prediction records.
- `reliability_eval_predictions_gemini3pro.json`
  Gemini 3 Pro prediction records.
- `reliability_eval_predictions_gpt4omini.json`
  GPT-4o-mini prediction records.
- `reliability_eval_predictions_gpt54.json`
  GPT-5.4 prediction records.
- `MMLU/`
  Curated MMLU workflow logs for manual inspection.
- `MATH/`
  Curated MATH workflow logs for manual inspection.


## Flag Accuracy

| model | flag_accuracy |
|---|---:|
| deepseek-chat | 0.9622 |
| gemini-3-pro-preview | 0.9656|
| gpt-4o-mini | 0.9489 |
| gpt-5.4 | 0.9644 |
