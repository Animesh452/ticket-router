#!/bin/bash
#SBATCH --job-name=ticket_generator
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/generator_%j.out
#SBATCH --error=logs/generator_%j.err

cd ~/ticket-router
~/.conda/envs/ticket_router/bin/python training/train_generator.py
