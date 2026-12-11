from pydantic import BaseModel, Field, model_validator

class BPETrainingConfig(BaseModel):
    input_path: str = "data/TinyStoriesV2-GPT4-train.txt"
    vocab_size: int = 10000
    # vocab_path: str = "checkpoints/tinystories10k_vocab.json"
    # merges_path: str = "checkpoints/tinystories10k_merges.txt"
    checkpoint_dir: str = "checkpoints/tinystories10k"
    special_tokens: list[str] = ["<|endoftext|>"]
    split_token: str = "<|endoftext|>"
    num_chunks: int = 2
    pretokenization_pattern: str = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    log_path: str = "logs/bpe_training.log"


class DatasetConfig(BaseModel):
    train_path: str = "data/TinyStoriesV2-GPT4-train-tokenized.bin"
    valid_path: str = "data/TinyStoriesV2-GPT4-valid-tokenized.bin"

class ModelConfig(BaseModel):
    vocab_size: int = 50257
    context_len: int = 1024
    d_model: int = 1600
    num_heads: int = 25
    d_ff: int = 4288
    num_layers: int = 48
    rope_theta: float = 10000.0

class OptimizerConfig(BaseModel):
    lr: float = 0.0001
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1

class LRSchedulerConfig(BaseModel):
    min_lr: float = 1e-5
    warmup_step: int = 100
    final_step: int = 10000

class LoggingConfig(BaseModel):
    log_path: str = "logs/training.log"
    use_wandb: bool = False
    entity: str = "soumitrapy-iit-madras"
    project: str = "cs336_assignment1_basics"
    name: str = "run_1"

class CheckpointConfig(BaseModel):
    checkpoint_dir: str = "checkpoints/testing"
    initial_checkpoint: str | None = None
    checkpoint_interval: int = 1000

class TrainingConfig(BaseModel):
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    lr_scheduler: LRSchedulerConfig = Field(default_factory=LRSchedulerConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    #
    steps: int = 10000
    batch_size: int = 3
    val_interval: int = 1000
    val_steps: int = 100
    device: str = "cpu"
    seed: int = 42
    kaggle: bool = False
    #initial_checkpoint: str | None = None

# class TrainingConfig(BaseModel):
#     model_config = {"extra": "ignore"}

#     #------ Dataset configuration ------
#     train_path: str = "data/TinyStoriesV2-GPT4-train-tokenized.bin"
#     valid_path: str = "data/TinyStoriesV2-GPT4-valid-tokenized.bin"
#     #------ Model configuration ------
#     vocab_size: int = 50257
#     context_len: int = 1024
#     d_model: int = 1600
#     num_heads: int = 25
#     d_ff: int = 4288
#     num_layers: int = 48
#     rope_theta: float = 10000.0
#     #------ Optimization configuration ------
#     lr: float = 0.0001
#     beta1: float = 0.9
#     beta2: float = 0.95
#     eps: float = 1e-8
#     weight_decay: float = 0.1
#     #------ LR Scheduler configuration ------
#     min_lr: float = 1e-5
#     warmup_step: int = 100
#     final_step: int = 10000
#     #------ Training configuration ------
#     n_steps: int = 10000
#     batch_size: int = 3

#     #------ Validation configuration ------
#     val_interval: int = 1000
#     val_steps: int = 100
#     #full_val_interval: int = 10000
#     #full_val_steps: int = 1000

#     #------ Checkpoint configuration ------
#     checkpoint_dir: str = "checkpoints/testing"
#     initial_checkpoint: str | None = None
#     checkpoint_interval: int = 1000
#     #------ Logging configuration ------
#     #log_interval: int = 100
#     log_path: str = "logs/training.log"
#     #------ WandB configuration ------
#     use_wandb: bool = False
#     project: str = "cs336_assignment1_basics"
#     entity: str = "soumitrapy-iit-madras"
#     run_name: str = "run_1"
#     #------ Miscellaneous configuration ------
#     device: str = "cpu"
#     seed: int = 42
#     kaggle: bool = False

#     # @model_validator(mode="before")
#     # @classmethod
#     # def auto_cast_types(cls, data):
#     #     if not isinstance(data, dict):
#     #         return data
#     #     for field_name, field_info in cls.model_fields.items():
#     #         if field_name not in data:
#     #             continue
#     #         value = data[field_name]
#     #         if isinstance(value, str):
#     #             try:
#     #                 target_type = field_info.annotation
#     #                 if target_type is float:
#     #                     data[field_name] = float(value)
#     #                 elif target_type is int:
#     #                     data[field_name] = int(float(value))
#     #             except (ValueError, TypeError):
#     #                 raise ValueError(f"Cannot convert value '{value}' of field '{field_name}' to {target_type}")
#     #     return data