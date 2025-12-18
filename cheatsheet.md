Commands to run the various finetuning & evaluation scripts


bolt task submit --config turi-config.yaml --interactive --tar .

export PATH="/miniconda/bin:$PATH"
eval "$(conda shell.bash hook)"
conda activate llmenv
pip3 install torch torchvision
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')"
pip3 install transformers>=4.37.0 huggingface-hub safetensors tokenizers tiktoken datasets accelerate tqdm wandb tensorboard scikit-learn matplotlib seaborn jupyter ipywidgets pandas numpy einops sentencepiece protobuf pyyaml regex



CUDA_VISIBLE_DEVICES=0 python 9-grpo-reasoning.py train --base-model qwen-3-0.6B.pth --out_dir $BOLT_ARTIFACT_DIR --epochs 20 --group_k 8

CUDA_VISIBLE_DEVICES=4 python 7-train_instruction_model.py full --base-model qwen-3-0.6B.pth --out_dir $BOLT_ARTIFACT_DIR --dataset reason-sm --epochs 3

CUDA_VISIBLE_DEVICES=7 python 8-train_dpo_model.py --base-model qwen-3-0.6B.pth --out_dir $BOLT_ARTIFACT_DIR --epochs 3


curl -fsSL https://ollama.com/install.sh | sh

ollama serve
ollama pull gpt-oss:20b

curl -X POST http://localhost:11434/api/generate -d '{"model": "gpt-oss:20b", "prompt": "Why is the sky blue?"}'

for file in $BOLT_ARTIFACT_DIR/7-sft/*responses.json; do
    python 7-analyze_model_responses.py "$file" --out_dir $BOLT_ARTIFACT_DIR/7-sft/.
done


Good value head trained with both SFT & base model: ppo_vh_only/1e4lrqwen-3-0.6B-sft-reason_e1-vh.pth


### Learnings
- PPO learning rate should be pretty small 1e-6 : its a lot of art to get the learning correctly where you have to monitor the policy does not go off track
- Value function is super important to be at least partially useful before policy training. Seemingly the bet results are when the value function has seen a wider distribution of generations for your reward function. That helps it estimately correctly and gives better advantage updates to the policy.
- For this toy example SFT gets you most of the way there. The marginal improvement on the SFTed checkpoint with PPO were low. Need really interesting reasoning tasks to make PPO shine. Formatting stuff is better handled by SFT.
- Learning rate scheduling is super important with PPO: 1e-5 did really well for the first 5 epochs but then the policy model collapses afterthat. 1e-6 stays more consistent but still has not discovered the right format. It would make sense to start at 1e-5 and then slowly taper that off.
- Would be good to have some ways to measure coherence within the reward functions so the model realizes when it collapses. At the moment the reward zero can be for good english with bad formatting as well as for garbled text.
- DPO collapses policy after one or two epochs
