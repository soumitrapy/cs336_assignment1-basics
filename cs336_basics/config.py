from pydantic import BaseModel, Field, model_validator

class BPETrainingConfig(BaseModel):
    input_path: str = "data/TinyStoriesV2-GPT4-train.txt"
    vocab_size: int = 10000
    # vocab_path: str = "checkpoints/tinystories10k_vocab.json"
    # merges_path: str = "checkpoints/tinystories10k_merges.txt"
    checkpoint_dir: str = "checkpoints/tinystories"
    special_tokens: list[str] = ["<|endoftext|>"]
    split_token: str = "<|endoftext|>"
    num_chunks: int = 2
    num_workers: int | None = None
    pretokenization_pattern: str = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    mp_method: str = "forkserver" # "fork", "spawn", "forkserver"
    heap_rebuild_ratio: int = 4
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
    alpha_min: float = 1e-5
    T_w: int = 100
    T_c: int = 10000

class LoggingConfig(BaseModel):
    log_path: str = "logs/training.log"
    log_wandb: bool = False

class WandBConfig(BaseModel):
    entity: str = "soumitrapy-iit-madras"
    project: str = "cs336_assignment1_basics"
    run_name: str = "run_1"

class CheckpointConfig(BaseModel):
    checkpoint_dir: str = "checkpoints/testing"
    upload_wandb: bool = False
    initial_checkpoint: str | None = None
    #checkpoint_interval: int = 

class TrainingConfig(BaseModel):
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    lr_scheduler: LRSchedulerConfig = Field(default_factory=LRSchedulerConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    wandb: WandBConfig = Field(default_factory=WandBConfig)
    #
    steps: int = 10000
    batch_size: int = 3
    val_interval: int = 5
    checkpoint_interval: int = 5
    val_size: int = None    # For full validation
    device: str = "cpu"
    seed: int = 42
    max_checkpoints: int | None = 2
    full_validation_end: bool = False  # Whether to perform full validation at the end of training

class InferenceConfig(BaseModel):
    checkpoint_path: str = None
    vocab_path: str = None
    merges_path: str = None
    device: str = "cpu"
    tau: float = 1.0
    p: float = 1.0
    max_new_tokens: int = 100