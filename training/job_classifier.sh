#!/bin/bash
#SBATCH --job-name=ticket_classifier
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/classifier_%j.out
#SBATCH --error=logs/classifier_%j.err

cd ~/ticket-router
~/.conda/envs/ticket_router/bin/python training/train_classifier.py
