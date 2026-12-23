# Paper Summary 1: Computational Lesions in Multilingual Language Models Separate Shared and Language-specific Brain Alignment

## Objective & Background

* The study directly investigates how the human brain represents diverse linguistic systems and whether multilingual large language models (LLMs) align with these neural representations using shared or language-specific parameters.

## Methodology

* The researchers used six different multilingual LLMs as controllable systems to predict functional magnetic resonance imaging (fMRI) responses.
* The neural data utilized was the exact dataset assigned to the project: ~100 minutes of naturalistic story listening to Le Petit Prince in native English, Chinese, and French across 112 participants (ds003643).
* Instead of just comparing standard outputs, the researchers introduced "computational lesions" by selectively zeroing out small sets of model parameters. They created two lesion conditions: one targeting parameters important across all languages (the shared core), and another targeting parameters specifically important for individual languages.

## Key Findings & Project Relevance

* **Shared Semantic Core:** Lesioning the compact shared parameter core reduced whole-brain encoding correlation by a massive 60.32% relative to the intact models. This strongly supports the hypothesis that a shared semantic retrieval target drives the majority of the alignment between LLMs and the brain during comprehension.
* **Language-Specific Role:** Conversely, introducing language-specific lesions preserved the cross-language separation in the embedding space but selectively weakened the brain predictivity only for the matched native language.
* **Decoding Design Validation:** The findings provide empirical backing for building one shared semantic retrieval target across languages first, while demonstrating that language-specific fine-tuning isolates distinct neural correlations.

# Paper Summary 2: Brain-Inspired fMRI-to-Text Decoding via Incremental and Wrap-Up Language Modeling

## Objective & Background

* Decoding natural language text from non-invasive brain signals like fMRI is a significant challenge in brain-computer interface (BCI) research.
* While recent large language models (LLMs) have enabled open-vocabulary fMRI-to-text decoding, existing frameworks typically process an entire fMRI sequence in a single step.
* This single-step processing leads to memory overload and semantic drift, causing performance degradation when handling long input sequences.

## Methodology (CogReader)

* The authors propose CogReader, a sequential fMRI-to-text decoding framework inspired by human cognitive strategies of segmented and inductive language processing.
* **Incremental Decoding:** The framework divides long fMRI time series into consecutive segments aligned with human comprehension lengths, decoding each segment incrementally (word-by-word).
* **Semantic Wrap-Up:** After a segment is decoded, a wrap-up mechanism summarizes its semantic content using a pretrained BERT model and an MLP layer. This summary is then incorporated as prior knowledge to guide the decoding of the subsequent segment, ensuring semantic continuity.
* **Text-Guided Masking for Representation Learning:** To extract better fMRI features, the method introduces a text-guided masking strategy within a Masked Autoencoder (MAE) framework. It utilizes attention distributions over key semantic tokens to selectively mask corresponding fMRI time frames, forcing the model to focus on neural activity at semantically salient moments.
* **Two-Stage Training:** The model is pretrained on a large-scale public fMRI dataset (HCP S1200) to learn general representations, and then fine-tuned on a target paired fMRI-text dataset (Narratives).

## Key Findings

* The proposed CogReader framework significantly outperforms state-of-the-art decoding methods, including UniCoRN, EEG-Text, BP-GPT, and PREDFT.
* The performance advantages of this brain-inspired method become increasingly pronounced as the length of the decoded text grows (tested across 20TR, 40TR, and 60TR time windows).
* Qualitative analyses show that the model accurately captures key content words, named entities, and narrative consistency better than competing methods.
* Ablation studies confirm that all core components—HCP pretraining, text-guided masking, and the sequential wrap-up decoding framework—contribute to the performance gains, with the sequential decoding framework providing the most substantial improvement.

# Paper Summary 3: Semantic Reconstruction of Continuous Language from Non-Invasive Brain Recordings

## Objective & Background

* The study aims to develop a non-invasive brain-computer interface (BCI) capable of decoding continuous, natural language from human brain activity.
* While previous non-invasive decoders were largely limited to predicting isolated words, letters, or closed vocabularies, this work demonstrates the ability to reconstruct the continuous semantic meaning of language using functional magnetic resonance imaging (fMRI).

## Methodology

* **Encoding Model:** The researchers trained subject-specific encoding models utilizing a generative pre-trained transformer (GPT). This model learns to predict fMRI brain responses based on the contextual semantic features of the words a subject is hearing.
* **Beam Search Decoding:** To reverse this process and reconstruct text from fMRI data, the system uses a beam search algorithm. It generates candidate word sequences, uses the encoding model to predict the expected brain activity for each sequence, and selects the sequences whose predicted neural activity most closely matches the actual recorded fMRI signals.
* **Training Data:** Subjects were scanned for an extensive period (approximately 16 hours) while passively listening to natural narrative podcasts to build robust, individualized models.

## Key Findings

* **Semantic Gist Recovery:** The decoder successfully reconstructs the "gist" or semantic meaning of the perceived speech. While it does not perfectly reproduce the exact word-for-word text, it accurately captures the core concepts and narrative flow.
* **Cross-Modal Decoding:** The system's decoding capabilities extend beyond passive auditory listening. It successfully reconstructed the meaning of silently imagined speech and the semantic content of silent short films the subjects were watching, strongly indicating that the decoder relies on shared, amodal semantic representations in the brain.
* **Privacy and Subject Cooperation:** The decoder requires extensive subject-specific training data and active subject cooperation. The decoding process can be consciously defeated if the subject performs a competing cognitive task (like covertly telling a different story or naming animals), highlighting important ethical implications for mental privacy.