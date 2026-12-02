# GLM-ASR speech transcription

`zai-org/GLM-ASR-Nano-2512` transcribes a complete audio clip into text.
The standalone Omni pipeline uses vLLM's GLM-ASR audio encoder, language
model and processor. The default deployment uses one GPU and greedy decoding.

## Transcribe an audio file

```bash
vllm serve zai-org/GLM-ASR-Nano-2512 --omni --port 8000
```

```bash
curl --fail-with-body http://localhost:8000/v1/audio/transcriptions \
    -F model=zai-org/GLM-ASR-Nano-2512 -F file=@speech.wav \
    -F response_format=json -F temperature=0
```

Read the transcript from the response's `text` field. The input file's
sampling rate is taken from its audio header.

## Offline inference

The prompt builder uses the model config loaded for the ASR stage. It accepts
a mono waveform and its original sample rate. Use `revision` on `Omni` to
pin the weights and tokenizer to the same snapshot.

```python
from vllm.multimodal.media.audio import load_audio
from vllm_omni import Omni
from vllm_omni.model_executor.models.glmasr.prompt import build_glmasr_prompt

if __name__ == "__main__":
    audio, rate = load_audio("speech.wav", sr=None, mono=True)
    omni = Omni(model="zai-org/GLM-ASR-Nano-2512")
    try:
        config = omni.engine.stage_vllm_configs[0].model_config
        prompt = build_glmasr_prompt(config, audio, rate)
        for result in omni.generate(prompt):
            print(result.outputs[0].text)
    finally:
        omni.close()
```

## Use as the input stage for JoyAI or AURA

Select the ASR model through the deployment profile. For JoyAI turn mode,
pass `--deploy-config vllm_omni/deploy/joyai_vl_interaction_glmasr.yaml` to
the JoyAI server. Requests carrying audio enter at GLM-ASR. Text and image
requests without audio enter at JoyAI directly. In mixed requests JoyAI
receives the transcript and the original visual input.

For duplex, select `joyai_vl_interaction_glmasr_duplex.yaml`,
`aura_omni_glmasr.yaml` or `aura_omni_v2_glmasr.yaml` from the deploy
directory with the corresponding conversation model. These profiles select
GLM-ASR for whole-turn transcription. The standalone GLM-ASR service accepts
file uploads independently of a duplex session.
