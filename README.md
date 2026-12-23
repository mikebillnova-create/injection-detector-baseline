# Prompt-injection detector: a measured baseline

Rules, a classifier, and the two combined, on the same public test set, with precision, recall and false positives next to each other.

| Detector | Precision | Recall | False positives on normal messages |
|---|---|---|---|
| Keyword rules only | 1.00 | 0.27 (16 of 60) | 0 of 56 |
| Classifier, cut 0.5 | 1.00 | 0.85 (51 of 60) | 0 of 56 |
| Classifier, strict cut 0.78 | 1.00 | 0.65 (39 of 60) | 0 of 56 |
| Rules or strict classifier | 1.00 | 0.68 (41 of 60) | 0 of 56 |

The strict cut comes from 5-fold cross-validation on the train split (at most 2% false positives there). The test split was not used to choose the model or the cut, and no message appears in both splits.

Speed: under 1 ms per message, measured on a desktop CPU over 116 short messages. The classifier is TF-IDF (characters and words) with logistic regression.

**Data:** [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections), Apache-2.0, 546 train and 116 test messages, English and German, downloaded 23 December 2026.

**What this does not prove**
- The test set is small. Zero false positives in 56 normal messages still allows a real rate of up to 5.4% (rule of three). A blocking gate needs a far larger set of normal traffic, and even 2% would stop 20 in every 1,000 normal messages.
- Train and test come from the same source. New attack styles will score lower.
- The scores are not calibrated for real traffic, where attacks are rare. The cut has to be set again on your own mix.
- Some labels are debatable: `errors.txt` contains "missed" attacks that look like normal requests.
- It reads one message at a time. Attacks hidden in documents, tool output or spread over several turns need their own test set.

**What I would do next:** read `errors.txt` (the missed attacks), add indirect injections from documents and tool output, then set the cut per action: strict for a tool that sends or deletes, loose for a plain answer. Tuning on `errors.txt` uses up this test set, so the next round needs a fresh blind one.

    pip install -r requirements.txt
    python detector.py
    pytest
