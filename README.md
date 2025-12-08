# 📝 Dialogue Summarization with T5-Small
Automated Conversation Summaries for Reducing Information Overload

## 🔷 BLUF — Bottom Line Up Front

This project implements an automated dialogue summarization system using the T5-Small transformer model and bert-base-uncased transformer model, fine-tuned on the SAMSum dataset.
These model produces short, accurate summaries of long chats, helping messaging platforms reduce information overload, enhance user experience, and improve retention.
Final ROUGE performance achieves strong baseline results, demonstrating the feasibility of deploying lightweight LLMs for real-time summarization.

## 📌 Project Overview

Modern messaging platforms generate massive, fast-paced group conversations. Users often miss important updates due to message overload, leading to frustration and disengagement.
This project builds an end-to-end summarization pipeline that converts multi-turn dialogues into concise summaries using fine-tuned T5-small and bert-base-uncased.

## 🎯 Objectives
- Build a reproducible pipeline for dialogue summarization
- Fine-tune the T5-small and bert-base-uncased model on conversational text
- Evaluate the model using ROUGE metrics
- Demonstrate business impact and real-world applicability
- Provide clear documentation and easy-to-run Colab notebook

 ## 💼 Business Impact

- Implementing automated conversation summarization enables:
      - 1. Reduced Cognitive Load

- Users spend less time scrolling through long chat histories.
     - 2. Improved Retention and Engagement

- Platforms with intelligent summarization keep users active and satisfied.
     - 3. Competitive Advantage

- Adds premium-value features like:
     - Daily chat digests
     - Meeting summary automation
     - Smart notifications

- 4. Scalability with Low Compute

- T5-small allows deployment even on resource-limited systems.

## 🧠 Model Architecture
| Component             | Details                                           |
| --------------------- | ------------------------------------------------- |
| **Encoder**           | T5-Small Encoder (pre-trained on C4)              |
| **Decoder**           | T5-Small Decoder (pre-trained on C4)              |
| **Task Format**       | Text-to-Text; input prefixed with `"summarize:"`  |
| **Loss Function**     | Cross-Entropy Loss (standard for seq2seq tasks)   |
| **Optimizer**         | AdamW                                             |
| **Learning Rate**     | 3e-4 (can be tuned)                               |
| **Max Input Length**  | 512 tokens                                        |
| **Max Output Length** | 128 tokens (typical for summaries)                |
| **Beam Search**       | Optional; often `num_beams=4` for improved output |

| Component                  | Details                                                                                                                                                           |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Encoder**                | BERT-base-uncased (pre-trained)                                                                                                                                   |
| **Decoder**                | Transformer-based decoder (learned from scratch or tied with BERT embeddings)                                                                                     |
| **Task Format**            | Text-to-text summarization (input: dialogue, output: summary)                                                                                                     |
| **Input Preprocessing**    | Tokenization using BERT tokenizer; max input length 512 tokens; add `[CLS]` and `[SEP]` tokens                                                                    |
| **Loss Function**          | Cross-Entropy Loss (standard for sequence generation)                                                                                                             |
| **Optimizer**              | AdamW                                                                                                                                                             |
| **Learning Rate**          | 3e-5 – 5e-5 (typical for fine-tuning BERT)                                                                                                                        |
| **Max Output Length**      | 128 tokens (for summary generation)                                                                                                                               |
| **Decoder Settings**       | Beam search (`num_beams=4`), `no_repeat_ngram_size=3` recommended                                                                                                 |
| **Special Considerations** | BERT is encoder-only; for seq2seq, use **EncoderDecoderModel** from Hugging Face: `BertTokenizer` + `BertModel` as encoder + small decoder like `BertLMHeadModel` |


## 📊 Success Metrics

Model quality is evaluated using standard summarization metrics:

| Metric         | Target | Achieved* |
| -------------- | ------ | --------- |
| **ROUGE-1**    | ≥ 0.40 | 0.411461  |
| **ROUGE-2**    | ≥ 0.20 | 0.174972  |
| **ROUGE-L**    | ≥ 0.35 | 0.323498  |
| **ROUGE-Lsum** | ≥ 0.35 | 0.323346  |

## 🛠 Tools & Technologies
- Python
- Hugging Face Transformers
- PyTorch
- Datasets (SAMSum)
- Evaluate (ROUGE)
- Matplotlib
- Google Colab
- T5-small (Text-to-Text Transfer Transformer)
- bert-base-uncased

## 🚀 Future Improvements
- 1. Technical Enhancements
    - Experiment with T5-base or LongT5
    - Add mixed-precision training for speed
    - Hyperparameter optimization with Optuna

- 2. Data Improvements
       - Augment dataset with meeting transcripts
       - Add noisy-chat data to improve robustness

- 3. Feature Extensions
     - Adjustable summary length (short/medium/long)
     - Multi-language support
     - Summary style (formal / casual / bullet points)
    
## 🙌 Acknowledgements
- SAMSum Dataset
- Hugging Face Transformers
- Google Colab

