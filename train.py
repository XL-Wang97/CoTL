import numpy as np
import torch
import os
import time
import math
from models.actor_critic import Actor, Critic
from utils.rsmt_utils import Evaluator
from utils.log_utils import *
import argparse
from utils.plot_curves import plot_curve
from torch.utils.data import Dataset, DataLoader
from utils.myutil import eval_distance, eval_distance2


# Arguments
parser = argparse.ArgumentParser()
parser.add_argument('--experiment', type=str, default='Scost', help='[Scost, S0.5cost0.5radius, S0.5cost0.5skew, S0.4cost0.3radius0.3skew]')
parser.add_argument('--degree', type=int, default=10, help='maximum degree of nets [10,15,20,25,30,35,40,50]')
parser.add_argument('--dimension', type=int, default=2, help='terminal representation dimension')
parser.add_argument('--batch_size', type=int, default=2048, help='test batch size')
parser.add_argument('--total_sample', type=int, default=1000000, help='total number of the sample')
parser.add_argument('--eval_size', type=int, default=10000, help='eval set size')
parser.add_argument('--seed', type=int, default=9, help='random seed')
parser.add_argument('--learning_rate', type=float, default=0.00025)
parser.add_argument('--base_dir', type=str, default='savenew/')

args = parser.parse_args()

if args.experiment == 'Scost':
    pcost = 1.0
    pradius = 0.0
    pskew = 0.0
elif args.experiment == 'S0.5cost0.5radius':
    pcost = 0.5
    pradius = 0.5
    pskew = 0.0
elif args.experiment == 'S0.5cost0.5skew':
    pcost = 0.5
    pradius = 0.0
    pskew = 0.5
elif args.experiment == 'S0.4cost0.3radius0.3skew':
    pcost = 0.4
    pradius = 0.3
    pskew = 0.3
else:
    raise ValueError(f"Unknown experiment type: {args.experiment}")


# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log_intvl = 100

start_time = time.time()

print('experiment', args.experiment)
base_dir = args.base_dir
exp_dir = base_dir + args.experiment + '/'
log_dir = exp_dir + 'rsmt' + str(args.degree) + '.log'
ckp_dir = exp_dir + 'rsmt' + str(args.degree) + '.pt'
best_ckp_dir = exp_dir + 'rsmt' + str(args.degree) + 'b.pt'

if not os.path.exists(exp_dir):
    os.makedirs(exp_dir)
    print('Created exp_dir', exp_dir)
else:
    print('Exp_dir', exp_dir, 'already exists')

loger = LogIt(log_dir)
print('Training started on device:', device)

best_eval = 10.0
best_kept = 0

# Initialize models
actor = Actor(args.degree, device).to(device)
critic = Critic(args.degree, device).to(device)
mse_loss = torch.nn.MSELoss()
optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.learning_rate, eps=1e-5)
evaluator = Evaluator()

# Set random seeds
np.random.seed(args.seed)
torch.manual_seed(args.seed)

# Generate datasets
eval_dataset = np.random.rand(args.eval_size, args.degree, args.dimension)
train_dataset = np.random.rand(args.total_sample, args.degree, args.dimension)

# Create dataloaders
train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False)

start_batch = 1

batch_idx = 0
for epoch in range(100):
    for input_batch in train_loader:
        batch_idx += 1
        print('\r current batch:', batch_idx, end='')
        
        # Training step
        actor.train()
        critic.train()
        input_batch = input_batch.to(device)
        outputs, log_probs = actor(input_batch)
        predictions = critic(input_batch)
        
        if args.experiment == 'Scost':
            lengths = evaluator.eval_batch(input_batch.cpu().detach().numpy(), outputs.cpu().detach().numpy(), args.degree)
            length_tensor = torch.tensor(pcost * lengths, dtype=torch.float).to(device)
        elif args.experiment == 'S0.5cost0.5radius':
            lengths = evaluator.eval_batch(input_batch.cpu().detach().numpy(), outputs.cpu().detach().numpy(), args.degree)
            radius = np.array(eval_distance(input_batch.cpu().detach().numpy(), outputs, [0] * input_batch.cpu().detach().numpy().shape[0]))
            length_tensor = torch.tensor(pcost * lengths + pradius * radius, dtype=torch.float).to(device)
        elif args.experiment == 'S0.5cost0.5skew':
            lengths = evaluator.eval_batch(input_batch.cpu().detach().numpy(), outputs.cpu().detach().numpy(), args.degree)
            skew = np.array(eval_distance2(input_batch.cpu().detach().numpy(), outputs, [0] * input_batch.cpu().detach().numpy().shape[0]))
            length_tensor = torch.tensor(pcost * lengths + pskew * skew, dtype=torch.float).to(device)
        elif args.experiment == 'S0.4cost0.3radius0.3skew':
            lengths = evaluator.eval_batch(input_batch.cpu().detach().numpy(), outputs.cpu().detach().numpy(), args.degree)
            radius = np.array(eval_distance(input_batch.cpu().detach().numpy(), outputs, [0] * input_batch.cpu().detach().numpy().shape[0]))
            skew = np.array(eval_distance2(input_batch.cpu().detach().numpy(), outputs, [0] * input_batch.cpu().detach().numpy().shape[0]))
            length_tensor = torch.tensor(pcost * lengths + pradius * radius + pskew * skew, dtype=torch.float).to(device)
        
        with torch.no_grad():
            disadvantage = length_tensor - predictions
        
        actor_loss = torch.mean(disadvantage * log_probs)
        critic_loss = mse_loss(predictions, length_tensor)
        loss = actor_loss + critic_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.)
        optimizer.step()

        # Log information at intervals
        if batch_idx % log_intvl == 0:
            print('[batch', str(batch_idx) + ',', 'time', str(int(time.time() - start_time)) + 's]')
            print('length ', lengths.mean())
            print('predict', predictions.cpu().detach().numpy().mean())

            # Evaluation step
            actor.eval()
            eval_lengths = []
            for eval_batch in eval_loader:
                eval_batch = eval_batch.to(device)
                with torch.no_grad():
                    outputs, _ = actor(eval_batch, True)
                lengths = evaluator.eval_batch(eval_batch.cpu().detach().numpy(), outputs.cpu().detach().numpy(), args.degree)
                radius = np.array(eval_distance(eval_batch.cpu().detach().numpy(), outputs, [0] * eval_batch.cpu().detach().numpy().shape[0]))
                skew = np.array(eval_distance2(eval_batch.cpu().detach().numpy(), outputs, [0] * eval_batch.cpu().detach().numpy().shape[0]))
                eval_lengths.append(pcost * lengths + pradius * radius + pskew * skew)
            eval_mean = np.concatenate(eval_lengths, -1).mean()
            eval_mean = torch.tensor(eval_mean, device=device)
            
            if eval_mean < best_eval:
                best_eval = eval_mean
                best_kept = 0
                # Save checkpoint
                torch.save({
                    'batch_idx': batch_idx,
                    'best_eval': best_eval,
                    'actor_state_dict': actor.state_dict(),
                    'critic_state_dict': critic.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict()
                }, best_ckp_dir)
                print('ckpt saved at', best_ckp_dir)
            else:
                best_kept += 1
            
            print('eval', eval_mean.item())
            print('best', best_eval, '(' + str(best_kept) + ')')

            loger.log_iter(batch_idx, {'eval': eval_mean.item(), 'best': best_eval, 'time': int(time.time() - start_time)})

# Save final model
torch.save({
    'batch_idx': batch_idx,
    'best_eval': best_eval,
    'actor_state_dict': actor.state_dict(),
    'critic_state_dict': critic.state_dict(),
}, ckp_dir)
print('ckpt saved at', ckp_dir)
print('Training process is over')
