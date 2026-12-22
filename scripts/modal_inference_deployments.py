import modal
import torch
from pydantic import BaseModel

from cs336_basics.config import InferenceConfig, TrainingConfig
from cs336_basics.utils.config_utils import load_config

from cs336_basics.bpe.tokenizer import BPETokenizer
from cs336_basics.models.transformer import TransformerLM
from cs336_basics.inference.inference import decoding



app = modal.App("cs336_assignment1-basics")

volume = modal.Volume.from_name(
    "cs336",
    create_if_missing=True,
    version=2,
)

base_image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_sync(
        uv_project_dir = ".",
    )
)

image = base_image.add_local_python_source("cs336_basics").add_local_dir("configs", "/configs")

@app.cls(
        image=image,
        volumes = {"/cs336": volume},
        gpu = "A10G",
        timeout=3600,
)
class Inferencer:
    config_path: str = modal.parameter()

    @modal.enter()
    def load_config(self):
        self.config = load_config(self.config_path)
        self.config = InferenceConfig(**self.config)
    
    @modal.enter()
    def load_model(self):
        checkpoint = torch.load(self.config.checkpoint_path, weights_only=False, map_location=self.config.device)
        train_config = TrainingConfig(**checkpoint['config'])
        self.model = TransformerLM(vocab_size=train_config.model.vocab_size,
                            context_len=train_config.model.context_len,
                            num_layers=train_config.model.num_layers,
                            d_model=train_config.model.d_model,
                            num_heads=train_config.model.num_heads,
                            d_ff=train_config.model.d_ff,
                            rope_theta=train_config.model.rope_theta,
                            ).to(self.config.device)
        self.model.load_state_dict(checkpoint["model"])

    @modal.enter()
    def load_tokenizer(self):
        self.tokenizer = BPETokenizer.from_file(vocab_filepath=self.config.vocab_path,
                                           merges_filepath=self.config.merges_path,
                                           special_tokens=["<|endoftext|>"],
                                           cache_size=2048)

    @modal.method()
    def generate(self, prompt: str) -> str:
        output = decoding(prompt=prompt,
                          model=self.model,
                          tokenizer=self.tokenizer,
                          tau=self.config.tau,
                          p=self.config.p,
                          max_new_tokens=self.config.max_new_tokens,
                          device=self.config.device)
        return output

# @app.local_entrypoint()
# def main():
#     inferencer = Inferencer(config_path ="/configs/inference_config.yaml")
#     text = "Once upon a time there was a king named "
#     output = inferencer.generate.remote(prompt=text)
#     print(f"Output: {output}")




web_image = base_image.uv_pip_install("fastapi[standard]==0.115.4", "starlette==0.41.2").add_local_python_source("cs336_basics").add_local_dir("configs", "/configs")

class GenerationRequest(BaseModel):
    prompt: str

@app.function(image=web_image)
@modal.fastapi_endpoint(method="POST", docs=True)
def web_generate(request: GenerationRequest):
    output = Inferencer(config_path="/configs/inference_config.yaml").generate.remote(request.prompt)
    return {"output": output}


# assets_path = Path(__file__).parent / "assets"
# ui_image = web_image.uv_pip_install("gradio~=4.44.0").add_local_dir(
#     assets_path, remote_path="/assets"
# )


