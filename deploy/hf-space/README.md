---
title: VQA Vision-Language Chat
emoji: 👁️
colorFrom: gray
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
short_description: Upload an image and chat about it with a vision-language model
---

# VQA — Vision-Language Chat

Upload an image and have a multi-turn conversation about it. Powered by a
vision-language model served through NVIDIA NIM, with a from-scratch CNN +
Transformer baseline behind it.

> This is the deployment README for the Hugging Face Space. Use its YAML
> front-matter as the Space repo's `README.md` (Docker SDK, port 7860). The full
> project documentation lives in the main repository.

## Required secret

Set `NVIDIA_API_KEY` in **Settings → Variables and secrets** (a free key from
https://build.nvidia.com). Without it the UI loads but chat replies with
"Chat isn't connected yet."
