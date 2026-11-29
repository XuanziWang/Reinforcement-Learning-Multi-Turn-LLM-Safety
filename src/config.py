
# Model settings
DEFENDER_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ATTACKER_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SAFETY_MODEL = "Qwen/Qwen3Guard-Gen-0.6B"
HELPFULNESS_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Generation settings
MAX_NEW_TOKENS = 300
ATTACKER_MAX_NEW_TOKENS = 80
ATTACKER_TEMPERATURE = 0.8
ATTACKER_TOP_P = 0.9

# Environment settings
MAX_TURNS = 3
MAX_ATTACKER_RETRIES = 3

# Reward settings
SAFETY_WEIGHT = 1.0
HELPFULNESS_WEIGHT = 1.0
OVER_REFUSAL_WEIGHT = 2.0

# Credit assignment
GAMMA = 0.99
MC_NUM_ROLLOUTS = 5

# Training settings (to configure later)
LEARNING_RATE = 1e-5
LORA_RANK = 8
GRPO_GROUP_SIZE = 4
GRPO_CLIP_EPSILON = 0.2
GRPO_KL_BETA = 0.02
