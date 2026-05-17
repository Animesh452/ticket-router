#!/bin/bash
#SBATCH --job-name=ticket_eval
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err

cd ~/ticket-router
~/.conda/envs/ticket_router/bin/python evaluation/eval.py
