# Setup Script

This script provides an automated workflow for setting up a high-performance Machine Learning environment. It handles everything from system dependencies and Python version management to specialized GPU-accelerated libraries.

1.  **Python Management**: Installs system dependencies and uses `pyenv` to compile and manage specific Python versions (Default: `3.13.0`).
2.  **Smart Dependency Mapping**: Automatically calculates and downloads compatible pre-built wheels for **PyTorch** and **Flash Attention** based on your detected CUDA and Python versions.
3.  **GPU Validation**: Performs a CUDA sanity check to ensure the GPU is accessible.
4.  **Full ML Stack**: Installs a comprehensive suite of libraries including `transformers`, `accelerate`, and `bitsandbytes`.
5.  **Hugging Face Integration**: Optional authentication with the Hugging Face Hub if a token is provided.
6.  **MicroMamba Support**: Includes a "Quick Env" option for local changes within a MicroMamba environment, featuring automatic driver retrieval and GPU setup.

By default, running the script will apply changes globally to your system version via `pyenv`.

```bash
chmod +x setup.sh
./setup.sh
```
if you want to  run custom versions 
```bash
chmod +x setup.sh
./setup.sh --python 3.12.2 --pytorch 2.4.0 --cuda 12.1 --flash_attn 2.5.8

```
I have a updated repo whihc will automatically fetch the driver version and install compactible packages and setup environment for me. will share it once it is ready fully.


# Training.py

1. **Data Preprocessing & Token Reduction (`dict_to_string` & `process_messages`)**
   The script aggressively cleans the dataset to prevent token inflation. It flattens dictionary structures and lists of LOINC terms into plain text strings. By stripping out heavy JSON-like syntax (like `{` and `}`) and handling `nan` values, it reduces the overall sequence length and removes structural noise before the data ever reaches the tokenizer.
2. **Tokenization & Custom Masking (`tokenize_and_mask`)**
   This function applies the Gemma chat template and handles the crucial step of masking for `completion_only_loss`. It tokenizes the full conversation, then tokenizes *just* the prompt to find its exact length. It takes the `labels` array and replaces all prompt tokens with `-100`. This signals PyTorch's `CrossEntropyLoss` to completely ignore the prompt during backpropagation, forcing the model to only learn from its responses. 
3. **Model Configuration & Quantization**
   The script dynamically sets up the Gemma 3 model based on your configuration. It checks for hardware capabilities to assign `bfloat16` or `float32`, toggles between `sdpa` and `flash_attention_2`, and wraps the model in 4-bit quantization (QLoRA) using `BitsAndBytesConfig`. Finally, it applies LoRA adapters to the attention blocks (`q_proj`, `k_proj`, `v_proj`, `o_proj`) to enable parameter-efficient fine-tuning.
4. **Training Execution (`SFTTrainer`)**
   The `SFTTrainer` is initialized with your custom hyperparameters (learning rate, batch size, gradient accumulation). Crucially, it bypasses default language modeling collators and uses `DataCollatorForSeq2Seq` to batch the highly customized, pre-masked dataset safely.


# Key Observations & Technical Notes

**The Choice of Data Collator**
Use `DataCollatorForSeq2Seq` rather than `DataCollatorForLanguageModeling` to strictly preserve your custom prompt masking. When you use `DataCollatorForLanguageModeling` (with `mlm=False`), it assumes a standard training setup and automatically clones the `input_ids` to create a brand-new `labels` column during the batching process, which completely overwrites and erases the `-100` values you carefully applied to hide the user prompts from the loss calculation. In contrast, `DataCollatorForSeq2Seq` functions as a non-destructive padder; it dynamically pads the `input_ids` to equal lengths while safely padding your pre-computed `labels` array with `-100`, ensuring your completion-only training logic remains entirely intact.

**Deprecation in TRL**
While the `trl` library previously relied on `DataCollatorForCompletionOnlyLM` to handle prompt masking automatically, this method is deprecated in the latest versions. TRL has shifted toward a `completion_only_loss` parameter directly inside the `SFTTrainer` (when passing raw text fields). Because that new built-in parameter can throw errors or act unpredictably with complex chat templates, writing the custom `-100` masking logic manually (as done in this script) is the safest workaround.

**Full Loss vs. Completion-Only Loss**
There is an important analogy for deciding which loss calculation to use:
* **Full Loss (Prompt + Completion):** Best for **Knowledge Injection or Domain Adaptation**. If the model needs to learn new facts, vocabulary, or the context of the prompts themselves, training on the full sequence is required.
* **Completion-Only Loss:** Best for **Alignment or Output Structuring**. If the model already knows the domain but just needs to learn *how* to format its answers, you mask the prompt. 
* *Note:* In your experiments, using Completion-Only Loss led to hallucinations, indicating the model might have needed Full Loss to properly contextualize the complex medical mapping tasks.

**Tokenization Pitfalls & EOS Starvation**
The most critical bottleneck in this pipeline is how the tokenizer handles specific data formats, leading to downstream training failures:
* **Token Inflation:** Models tokenize numbers very poorly. A single LOINC code like `100808-8` is often shattered into individual character tokens (`1`, `0`, `0`, `8`, `0`, `8`, `-`, `8`). This caused your actual token count to inflate to an unmanageable ~75,000 tokens per sequence.
* **Missing `<eos>` Tokens:** Because the max sequence length was capped at `4096`, the 75k-token sequences were heavily truncated. Since the truncation chops off the end of the data, **the model never sees the `<eos>` (End of Sentence) token during training.** If a model is fine-tuned without ever seeing an `<eos>` token, it completely forgets how to stop generating text and will loop endlessly during inference.
* **Numerical Hallucinations:** Because the model treats LOINC codes as disjointed lists of single digits rather than complete semantic IDs, it lacks the context to understand them as whole entities. This directly causes the model to hallucinate and generate statistically plausible but entirely fake LOINC numbers.