import os
import re
import json
import torch
from rlhf import RLHFConfig
from trainer import TrainingConfig


class Config:
    _instance = None
    _initialized = False

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(Config, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        if Config._initialized:
            return

        self._load_environment_variables()
        self._determine_precision()
        self._determine_model_topology()
        self._calculate_training_parameters()
        self._setup_repositories()
        self._calculate_timing()

        Config._initialized = True

    def _load_environment_variables(self):
        self.IS_SPACE = bool(os.environ.get("SPACE_ID"))

        self.epochs = float(os.environ.get("EPOCHS", "3"))
        self.lr = float(os.environ.get("LEARNING_RATE", "3e-4"))

        self.TARGET_PARAMETERS = int(float(os.environ.get("TARGET_PARAMETERS", "2e8")))

        self.VOCAB_SIZE = int(os.environ.get("VOCAB_SIZE", "52000"))
        self.BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
        self.RESUME = os.environ.get("RESUME", "false").lower() == "true"
        self.MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "2048"))
        self.WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "1e-2"))
        self.GRADIENT_ACCUMULATION_STEPS = int(
            os.environ.get("GRADIENT_ACCUMULATION_STEPS", "2")
        )
        self.TIMEOUT_BUFFER = int(os.environ.get("TIMEOUT_BUFFER", "20"))

        self.PRECISION = os.environ.get("PRECISION", "auto").lower()
        self.TIE_WORD_EMBEDDINGS = (
            os.environ.get("TIE_WORD_EMBEDDINGS", "true").lower() == "true"
        )

        self.MAX_RETRIES = 5
        self.MAX_CONSECUTIVE_NAN_STEPS = int(
            os.environ.get("MAX_CONSECUTIVE_NAN_STEPS", "50")
        )
        self.SEED = 42

        self.RLVR_BOOL = os.environ.get("RLVR", "false").lower() == "true"
        self.RLHF_BOOL = (
            os.environ.get("RLHF", "false").lower() == "true" and not self.RLVR_BOOL
        )
        self.RL_BOOL = self.RLHF_BOOL or self.RLVR_BOOL
        self.INSTRUCT_FINETUNE_BOOL = (
            os.environ.get("INST", "false").lower() == "true" and not self.RL_BOOL
        )
        self.INST_SUFFIX = os.environ.get("INST_SUFFIX", "it")
        self.RL_SUFFIX = (
            os.environ.get("RLVR_SUFFIX", "rlvr")
            if self.RLVR_BOOL
            else os.environ.get("RL_SUFFIX", "rl")
        )

        self.REWARD_MODEL = os.environ.get("REWARD_MODEL", "")
        self.REWARD_TEMPLATE = os.environ.get("REWARD_TEMPLATE", "").replace(
            "\\n", "\n"
        )
        self.REWARD_LABEL = os.environ.get("REWARD_LABEL", "")
        self.REWARD_TRUST_REMOTE_CODE = (
            os.environ.get("REWARD_TRUST_REMOTE_CODE", "false").lower() == "true"
        )
        if self.RLHF_BOOL and not self.REWARD_MODEL:
            raise ValueError("RLHF=true needs REWARD_MODEL set to a scorer model.")

        self.VERIFIER_DATASET = os.environ.get(
            "RLVR_DS", "open-thoughts/OpenThoughts-Agent-v1-RL"
        )
        if self.VERIFIER_DATASET.lower() == "none":
            self.VERIFIER_DATASET = ""
        if self.RLVR_BOOL and not self.VERIFIER_DATASET:
            raise ValueError(
                "RLVR=true needs RLVR_DS set to a dataset with prompts and verifiers."
            )

        self.RL_STEPS = int(os.environ.get("RL_STEPS", "300"))
        self.RL_LEARNING_RATE = float(os.environ.get("RL_LEARNING_RATE", "2e-5"))
        self.RL_PROMPTS_PER_STEP = int(os.environ.get("RL_PROMPTS_PER_STEP", "8"))
        self.RL_ROLLOUTS = int(os.environ.get("RL_ROLLOUTS", "8"))
        self.RL_MAX_NEW_TOKENS = int(
            os.environ.get("RL_MAX_NEW_TOKENS", "512" if self.RLVR_BOOL else "256")
        )
        self.RL_MAX_COMMANDS = int(os.environ.get("RL_MAX_COMMANDS", "10"))
        self.RL_EPISODE_TOKENS = int(
            os.environ.get("RL_EPISODE_TOKENS", min(1024, self.MAX_LENGTH // 2))
        )
        self.RL_OUTPUT_TOKENS = self.RL_EPISODE_TOKENS // 6
        self.RL_TARGET_KL = float(os.environ.get("RL_TARGET_KL", "0.1"))
        self.RL_EVALUATION_PROMPTS = 128

        self.INPUT_DATASET = os.environ.get("INPUT_DS", "nroggendorff/microrpus")
        self.INSTRUCT_DATASET = os.environ.get("INST_DS", "nroggendorff/elephant")
        self.base_output_repo = os.environ.get("OUTPUT_REPO", "nroggendorff/smallama")

        self.space_timeout = os.environ.get("STARTUP_DURATION_TIMEOUT", "350m")

        self.CUSTOM_PROCESSOR = os.environ.get(
            "CUSTOM_PROCESSOR",
            (
                "conversation = [];"
                "parts = text.split('<|end|>');"
                "[conversation.extend(["
                "    {'role': 'user', 'content': parts[i].replace('<|user|>', '').strip()},"
                "    {'role': 'assistant', 'content': parts[i + 1].replace('<|bot|>', '').strip()}"
                "]) for i in range(0, len(parts) - 1, 2) if i + 1 < len(parts)];"
                "result = tok.apply_chat_template(conversation, tokenize=False) "
                "if isinst and conversation "
                "else (tok.bos_token + text + tok.eos_token)"
            ),
        )

        self.SPECIAL_TOKENS = json.loads(
            os.environ.get(
                "SPECIAL_TOKENS",
                json.dumps(
                    {
                        "bos_token": "<s>",
                        "eos_token": "</s>",
                        "unk_token": "<unk>",
                        "pad_token": "<pad>",
                        "mask_token": "<mask>",
                        "additional_special_tokens": ["<|user|>", "<|bot|>", "<|end|>"],
                    }
                ),
            )
        )

        self.CHAT_TEMPLATE = os.environ.get(
            "CHAT_TEMPLATE",
            "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if message['role'] == 'user' %}{{ '<|user|>\n' + message['content'] + '<|end|>\n' }}{% elif message['role'] == 'assistant' %}{{ '<|bot|>\n' + message['content'] + '<|end|>\n' + eos_token}}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}",
        )

    def _determine_precision(self):
        if self.PRECISION == "bf16":
            self.BF16, self.FP16 = True, False
        elif self.PRECISION == "fp16":
            self.BF16, self.FP16 = False, True
        elif self.PRECISION == "fp32":
            self.BF16, self.FP16 = False, False
        else:
            self.BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            self.FP16 = torch.cuda.is_available() and not self.BF16

    @staticmethod
    def _kv_heads_for(num_attention_heads):
        candidate = max(1, round(num_attention_heads / 4))
        while num_attention_heads % candidate != 0:
            candidate -= 1
        return candidate

    def _determine_model_topology(self):
        best_diff = float("inf")
        best_config = None

        for hidden_size in range(128, 16384 + 1, 128):
            intermediate_size = ((int(8 * hidden_size / 3) + 255) // 256) * 256
            num_attention_heads = hidden_size // 128
            num_key_value_heads = self._kv_heads_for(num_attention_heads)
            head_dim = hidden_size // num_attention_heads

            min_layers = max(4, hidden_size // 128)
            max_layers = max(8, hidden_size // 32)

            for num_layers in range(min_layers, max_layers + 1):
                embeddings_params = (
                    self.VOCAB_SIZE * hidden_size
                    if self.TIE_WORD_EMBEDDINGS
                    else 2 * self.VOCAB_SIZE * hidden_size
                )

                attention_params = 2 * (hidden_size**2) + 2 * hidden_size * (
                    num_key_value_heads * head_dim
                )

                mlp_params = 3 * hidden_size * intermediate_size

                layernorm_params = 2 * hidden_size

                layer_params = num_layers * (
                    attention_params + mlp_params + layernorm_params
                )

                final_norm_params = hidden_size

                total_params = embeddings_params + layer_params + final_norm_params
                diff = abs(total_params - self.TARGET_PARAMETERS)

                if diff < best_diff:
                    best_diff = diff
                    best_config = (
                        hidden_size,
                        num_layers,
                        intermediate_size,
                        total_params,
                        num_key_value_heads,
                    )
                elif total_params > self.TARGET_PARAMETERS and diff > best_diff:
                    break

        self.HIDDEN_SIZE = best_config[0]
        self.NUM_HIDDEN_LAYERS = best_config[1]
        self.INTERMEDIATE_SIZE = best_config[2]
        self.NUM_ATTENTION_HEADS = self.HIDDEN_SIZE // 128
        self.NUM_KEY_VALUE_HEADS = best_config[4]
        self.TOTAL_MODEL_PARAMS = best_config[3]

        override = os.environ.get("NUM_KEY_VALUE_HEADS")
        if override:
            override = int(override)
            if self.NUM_ATTENTION_HEADS % override == 0:
                self.NUM_KEY_VALUE_HEADS = override
            else:
                print(
                    f"NUM_KEY_VALUE_HEADS={override} does not evenly divide "
                    f"NUM_ATTENTION_HEADS={self.NUM_ATTENTION_HEADS}, "
                    f"using computed default {self.NUM_KEY_VALUE_HEADS}"
                )

    def _calculate_training_parameters(self):
        self.EPOCHS = self.epochs
        self.LEARNING_RATE = self.lr
        self.WARMUP_STEPS = int(os.environ.get("WARMUP_STEPS", "0"))

        if self.RL_BOOL:
            self.LEARNING_RATE = self.RL_LEARNING_RATE
            self.WARMUP_STEPS = 10
            self.WEIGHT_DECAY = 0.0
            self.GRADIENT_ACCUMULATION_STEPS = 1

    def _setup_repositories(self):
        model_size_suffix = self._calculate_model_size_suffix()
        self.OUTPUT_REPO = f"{self.base_output_repo}-{model_size_suffix}"
        self.INPUT_REPO = os.environ.get("INPUT_REPO", self.OUTPUT_REPO)
        self.INPUT_TOKENIZER = os.environ.get("INPUT_TOK", self.INPUT_REPO)
        self.INSTRUCT_REPO = os.environ.get(
            "INSTRUCT_REPO", f"{self.OUTPUT_REPO}-{self.INST_SUFFIX}"
        )
        self.RL_OUTPUT_REPO = f"{self.OUTPUT_REPO}-{self.RL_SUFFIX}"

    def _calculate_timing(self):
        int_space_timeout = int(re.sub(r"\D", "", self.space_timeout))

        if self.space_timeout.endswith("m"):
            self.SPACE_TIMEOUT = int_space_timeout
        elif self.space_timeout.endswith("h"):
            self.SPACE_TIMEOUT = int_space_timeout * 60
        else:
            print(
                "Invalid STARTUP_DURATION_TIMEOUT format.",
                "Use 'm' for minutes or 'h' for hours.",
                "Falling back to 30 minutes.",
            )
            self.SPACE_TIMEOUT = 30

        self.TIMEOUT = self.SPACE_TIMEOUT - self.TIMEOUT_BUFFER

    def _calculate_model_size_suffix(self):
        total_params = self.TOTAL_MODEL_PARAMS

        if total_params < 1e9:
            return f"{int(total_params / 1e6)}m"
        else:
            val = round(total_params / 1e9, 1)
            if val == int(val):
                return f"{int(val)}b"
            return f"{val}b"

    def get_custom_processor(self):
        try:
            func_code = f"def process(text, tok, isinst):\n    {self.CUSTOM_PROCESSOR}\n    return result"
            local_scope = {}
            exec(func_code, {"__builtins__": __builtins__}, local_scope)
            return local_scope["process"]
        except Exception as e:
            print(f"Error compiling CUSTOM_PROCESSOR: {e}")
            raise

    def getDeepSpeedConfig(self):
        total_batch_size = (
            self.BATCH_SIZE
            * self.GRADIENT_ACCUMULATION_STEPS
            * int(os.environ.get("WORLD_SIZE", 1))
        )

        precision_config = (
            {"bf16": {"enabled": True}}
            if self.BF16
            else {
                "fp16": {
                    "enabled": self.FP16,
                    "auto_cast": False,
                    "loss_scale": 0,
                    "loss_scale_window": 1000,
                    "initial_scale_power": 16,
                    "hysteresis": 2,
                    "min_loss_scale": 1,
                },
                "communication_data_type": "fp16",
            }
        )

        return {
            "zero_optimization": {
                "stage": 2,
                "offload_optimizer": {"device": "none"},
                "offload_param": {"device": "none"},
                "overlap_comm": True,
                "contiguous_gradients": True,
                "sub_group_size": 1e9,
                "reduce_bucket_size": 5e8,
                "allgather_partitions": True,
                "allgather_bucket_size": 5e8,
                "reduce_scatter": True,
                "round_robin_gradients": True,
            },
            **precision_config,
            "gradient_clipping": 1.0,
            "train_batch_size": total_batch_size,
            "train_micro_batch_size_per_gpu": self.BATCH_SIZE,
            "gradient_accumulation_steps": self.GRADIENT_ACCUMULATION_STEPS,
            "wall_clock_breakdown": False,
            "steps_per_print": 2000000000,
        }

    def getConfig(self):
        arguments = dict(
            output_dir="model",
            num_train_epochs=self.EPOCHS,
            per_device_train_batch_size=self.BATCH_SIZE,
            learning_rate=self.LEARNING_RATE,
            warmup_steps=self.WARMUP_STEPS,
            weight_decay=self.WEIGHT_DECAY,
            gradient_accumulation_steps=self.GRADIENT_ACCUMULATION_STEPS,
            fp16=self.FP16,
            bf16=self.BF16,
            logging_steps=(
                max(self.BATCH_SIZE, int(self.WARMUP_STEPS))
                if self.WARMUP_STEPS > 0
                else self.BATCH_SIZE
            ),
            deepspeed=self.getDeepSpeedConfig(),
            use_liger_kernel=True,
            max_length=self.MAX_LENGTH,
            gradient_checkpointing=True,
            dataloader_num_workers=4,
            dataloader_pin_memory=True,
            remove_unused_columns=True,
            lr_scheduler_type="cosine",
            adam_beta1=0.9,
            adam_beta2=0.95,
            max_grad_norm=1.0,
            dataloader_persistent_workers=True,
            dataloader_prefetch_factor=2,
            mask_user_tokens=self.INSTRUCT_FINETUNE_BOOL,
            max_consecutive_nan_steps=self.MAX_CONSECUTIVE_NAN_STEPS,
        )
        if not self.RL_BOOL:
            return TrainingConfig(**arguments)

        return RLHFConfig(
            **arguments,
            steps=self.RL_STEPS,
            prompts_per_step=self.RL_PROMPTS_PER_STEP,
            rollouts_per_prompt=self.RL_ROLLOUTS,
            max_new_tokens=self.RL_MAX_NEW_TOKENS,
            temperature=1.0,
            margin=0.5,
            clip_range=0.2,
            target_kl=self.RL_TARGET_KL,
            updates_per_step=2,
            evaluations=10,
            patience=5,
            evaluation_prompts=self.RL_EVALUATION_PROMPTS,
            evaluation_samples=1,
            parallel_episodes=256,
            episode_tokens=self.RL_EPISODE_TOKENS,
            output_tokens=self.RL_OUTPUT_TOKENS,
            warm_up_learning_rate=1e-4,
            seed=self.SEED,
        )
