# Scout by Quantura · Local model research preview

[Download the research pack](https://github.com/tamzid2001/scout-edge-models/releases/download/research-v0.1.0/scout-edge-research-v0.1.0.zip) · [Checksums](SHA256SUMS) · [Terms](LICENSE.md)

Classify a short request on your own computer. Choose one model, download its matching base once, then disconnect and run a local example. No account or hosted inference is required. The pack contains small Scout adapters, a Python runner and notices. Base weights are separate.

**Experimental only.** Predictions are labels. Never use them to approve content, execute code, grant permission or trigger a device action. These models can make mistakes on ordinary and negative requests. Scout’s production chat model is unchanged.

|Command name|Backbone and base download|What Scout trained|Example|
|---|---|---|---|
|search|[EmbeddingGemma 2](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF) Q8, 310 MB|INT8 projection from 768 pooled coordinates into eight help topics|Where can I find my uploads?|
|actions|[FunctionGemma 270M](https://huggingface.co/ggml-org/functiongemma-270m-it-GGUF) Q8, 292 MB|INT8 projection from 640 pooled coordinates into five mobile intents or no action|Read the gyroscope.|
|e2b|[Gemma 4 E2B](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF) Q4, 2.84 GB|Rank-eight LoRA on query and output attention in three layers for routing|Design a UI with a checkbox.|

The two INT8 projections use frozen language models. The mobile intent profile is Quantura’s adaptation of FunctionGemma for Scout. It does not contain the Google Mobile Actions LiteRT checkpoint. The E2B profile does not generate chat answers.

## Run locally

Use Python 3.10 or newer and place the matching [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) llama-server binary and its runtime libraries on your system path. Extract all files together. Read [the terms](LICENSE.md) first. Use or distribute the FunctionGemma component only if you agree to the [Gemma Terms of Use](terms.txt) and [Prohibited Use Policy](prohibited-use.md).

```sh
shasum -a 256 -c SHA256SUMS
python3 scout_local.py search --download
python3 scout_local.py search
```

Replace search with actions or e2b in both commands to try another profile. Type a short example when prompted. The three examples above returned files, gyroscope and interface in a CPU test. You can use an already downloaded base with the exact [manifest](manifest.json) digest.

```sh
python3 scout_local.py search --base /path/to/embeddinggemma-2-Q8_0.gguf
```

The runner checks size and SHA-256 before loading, starts a temporary authenticated model process on loopback, and stops it after one query. It does not require access to a microphone, sensors, private files, chat history or tools. It does not store prompts. Use synthetic examples and plain text. Delete the extracted pack and the corresponding digest-named file in ~/.cache/scout-quantura to remove the preview.

## What was measured

Counts below use English synthetic requests. Related paraphrases share intent and vocabulary. Treat these as engineering tests, with limited evidence about real users. Fresh prompts were held out of fitting. Regression prompts informed subsequent data revisions.

|Task|Comparison|Selected adapter|Limitations|
|---|---|---|---|
|Help topic|43/64 using nearest description|64/64 regression and 16/16 new|Only eight labels. No general document search evaluation.|
|Mobile intents|23/48 using nearest description|34/48 regression, 12/12 known denials, 18/21 follow-up and 19/22 latest|One new negative request was misclassified. A previous revision scored 44/48 with only 5/12 correct denials.|
|E2B routing|243/576 with frozen E2B|526/576 after training|Seven incorrect allow predictions and 19 missed benign cases. The runner excludes public approval labels.|

The help and intent scores use the exact Q8 backbones here. E2B scores were measured during training before quantization. The runner limits E2B to planning labels, so the full training comparison does not describe the deployed accuracy of that restricted path. [CPU smoke measurements](cpu-replay.json) cover one example per downloaded profile on Linux x86-64 including process startup. No physical phone, battery, thermal, language coverage or universal hardware claims have been validated. Use a compatible runtime with enough memory and storage.

The projections were fitted on 368 and 616 synthetic examples respectively. Each uses mean pooling, L2 normalization, a learned affine classifier, validation-based checkpoint selection and row-wise signed INT8 quantization. The E2B adapter was fitted for two epochs on 2,053 synthetic examples and exported to FP16 GGUF. This release includes no personal records, model credentials, upstream base weights or application source.
