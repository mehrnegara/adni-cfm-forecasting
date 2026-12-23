import torch, torch.nn as nn, numpy as np
from tqdm import tqdm
from ema_pytorch import EMA


def get_activation(activation):
    if activation == 'ReLU':
        return nn.ReLU()
    elif activation == 'SiLU':
        return nn.SiLU()
    elif activation == 'Tanh':
        return nn.Tanh()
    elif activation == 'Sigmoid':
        return nn.Sigmoid()
    elif activation == 'LeakyReLU':
        return nn.LeakyReLU()
    elif activation == 'ELU':
        return nn.ELU()
    elif activation == 'GELU':
        return nn.GELU()
    else:
        raise ValueError(f"Unsupported activation function: {activation}")

class modelNN2(nn.Module):
    def __init__(self, n_dim_x=1, n_dim_y=1, width=256, depth=4, activation='ReLU'):
        super(modelNN2, self).__init__()
        self.activation = nn.ReLU() if activation == 'ReLU' else nn.SiLU()
        self.n_dim_x = n_dim_x
        self.n_dim_y = n_dim_y
        self.n_dim = n_dim_x + n_dim_y
        self.width = width
        layers = [nn.Linear(self.n_dim + 4, width), self.activation]
        for _ in range(depth - 1):
            layers.append(nn.Linear(width, width))
            layers.append(self.activation)
        layers.append(nn.Linear(width, n_dim_x))
        self.fc = nn.Sequential(*layers)

    def forward(self, x, t):
        t = t.squeeze()
        embed = [t - 0.5, torch.cos(2*np.pi*t), torch.sin(2*np.pi*t), -torch.cos(4*np.pi*t)]
        embed = torch.stack(embed, dim=-1)
        x_inp = torch.cat([x, embed], dim=-1)
        return self.fc(x_inp)


def return_model(model_type):
    if model_type == 'modelNN2':
        return modelNN2
    raise ValueError(f"Unsupported model type: {model_type}")


class Flow(nn.Module):
    def __init__(self, n_dim_x=1, n_dim_y=1, width=256, depth=4, activation='ReLU', model_type='modelNN2', device='cpu', prior_to_posterior=False):
        super().__init__()
        self.net = return_model(model_type)(n_dim_x=n_dim_x, n_dim_y=n_dim_y, width=width, depth=depth, activation=activation).to(device)
        self.loss_func = nn.MSELoss(reduction='mean')
        self.device = device
        self.prior_to_posterior = prior_to_posterior
        self.vel_ema = EMA(self.net, beta=0.9999)
    def forward(self, x, y, t, ema=False):
        inp = torch.cat([x, y], dim=-1)
        return self.net(inp, t) if not ema else self.vel_ema.ema_model(inp, t)

    def x_t(self, x_0, x_1, z, t):
        return t* (x_1 - x_0) + x_0

    def dot_x_t(self, x_0, x_1, z, t):
        return x_1 - x_0

    def loss(self, x_0, x_1, y, z, t, ema=False):
        x_t = self.x_t(x_0, x_1, z, t)
        dot_x_t = self.dot_x_t(x_0, x_1, z, t)
        out = self(x_t, y, t, ema=ema)
        return self.loss_func(out, dot_x_t)


    def train(
        self,
        X,
        Y,
        X_test,
        Y_test,
        n_iters,
        batch_size,
        lr,
        save_path=None,
        ema=False,
        validation_metric_fn=None,
        validation_metric_interval=1000,
        early_stopping=False,
        early_stopping_patience=5,
        early_stopping_min_delta_relative=1e-3,
        early_stopping_min_updates=10000,
        validation_loss_window=500,
    ):
        optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0, amsgrad=False)
        train_loss_history = []
        test_loss_history = []
        test_loss_moving_avg_list = []
        selection_metric_updates = []
        selection_metric_values = []
        best_selection_metric = np.inf
        best_selection_iteration = None
        best_net_state = None
        best_ema_state = None
        stale_validation_checks = 0
        stopped_iteration = None
        window_size = int(validation_loss_window)
        save_freq = 1000
        update_freq = 10

        if int(validation_metric_interval) <= 0:
            raise ValueError("validation_metric_interval must be positive.")
        if int(early_stopping_patience) <= 0:
            raise ValueError("early_stopping_patience must be positive.")
        if float(early_stopping_min_delta_relative) < 0.0:
            raise ValueError("early_stopping_min_delta_relative cannot be negative.")
        if int(early_stopping_min_updates) < 0:
            raise ValueError("early_stopping_min_updates cannot be negative.")
        # When no callback is supplied, checkpointing and early stopping use
        # the aligned-validation velocity-matching objective computed below.
        # Predictive sparse-rollout metrics are never computed inside this
        # training loop.

        assert X.shape[0] == Y.shape[0], "X and Y must have the same number of samples"
        assert X_test.shape[0] == Y_test.shape[0], "X_test and Y_test must have the same number of samples"

        self.net.train()
        pbar = tqdm(range(n_iters), desc="Loss: ", ncols=100, colour='green')
        for i in pbar:
            self.net.train(mode=True)
            # randomly sample indices for the batch
            idx_1 = torch.randint(0, X.shape[0], (batch_size,))

            x_1 = X[idx_1].to(self.device)
            y = Y[idx_1].to(self.device)

            if self.prior_to_posterior:
                pos_ = torch.randperm(idx_1.shape[0])
                idx_0 = idx_1[pos_]
                x_0 = X[idx_0].to(self.device)
                y_0 = Y[idx_0].to(self.device)
            else:
                x_0 = torch.randn_like(x_1).to(self.device)

            z = torch.randn_like(x_1).to(self.device)

            eps = 1e-8  # small positive number
            t = (torch.rand(batch_size, 1) * (1 - eps) + eps).to(self.device) # t ~ U[eps, 1)

            loss = self.loss(x_0, x_1, y, z, t, ema=False)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            self.vel_ema.update()

            if (i+1) % update_freq == 0:
                pbar.set_description(f"Loss: {loss.item():.4f}")

            train_loss_history.append(loss.item())

            # Validation loss on a random batch of the aligned validation pairs.
            with torch.no_grad():
                self.net.eval()
                idx_test = torch.randint(0, X_test.shape[0], (batch_size,))
                x_1_test = X_test[idx_test].to(self.device)
                y_test = Y_test[idx_test].to(self.device)

                if self.prior_to_posterior:
                    pos_test = torch.randperm(idx_test.shape[0])
                    idx_0_test = idx_test[pos_test]
                    x_0_test = X_test[idx_0_test].to(self.device)
                    y_0_test = Y_test[idx_0_test].to(self.device)
                else:
                    x_0_test = torch.randn_like(x_1_test).to(self.device)

                z_test = torch.randn_like(x_1_test).to(self.device)

                eps = 1e-8
                t_test = (torch.rand(batch_size, 1) * (1 - eps) + eps).to(self.device) # t ~ U[eps, 1)

                test_loss = self.loss(x_0_test, x_1_test, y_test, z_test, t_test, ema=ema)
                test_loss_history.append(test_loss.item())

                # compute moving average of test loss by averaging the test losses over the last 'window_size' iterations
                if len(test_loss_history) >= window_size:
                    moving_avg_test_loss = np.mean(test_loss_history[-window_size:])
                    test_loss_moving_avg_list.append(moving_avg_test_loss)
                else:
                    moving_avg_test_loss = np.mean(test_loss_history)
                    test_loss_moving_avg_list.append(moving_avg_test_loss)

            should_stop = False
            current_iteration = i + 1
            if (
                current_iteration % int(validation_metric_interval) == 0
                or current_iteration == int(n_iters)
            ):
                selection_metric = (
                    float(validation_metric_fn(self, current_iteration))
                    if validation_metric_fn is not None
                    else float(moving_avg_test_loss)
                )
                if not np.isfinite(selection_metric):
                    raise ValueError(
                        f"Non-finite validation selection metric at update {current_iteration}."
                    )
                selection_metric_updates.append(current_iteration)
                selection_metric_values.append(selection_metric)
                required_change = (
                    abs(float(best_selection_metric))
                    * float(early_stopping_min_delta_relative)
                    if np.isfinite(best_selection_metric)
                    else 0.0
                )
                if selection_metric < best_selection_metric - required_change:
                    best_selection_metric = selection_metric
                    best_selection_iteration = current_iteration
                    best_net_state = {
                        key: value.detach().cpu().clone()
                        for key, value in self.net.state_dict().items()
                    }
                    best_ema_state = {
                        key: value.detach().cpu().clone()
                        for key, value in self.vel_ema.ema_model.state_dict().items()
                    }
                    stale_validation_checks = 0
                    if save_path is not None:
                        torch.save(best_net_state, save_path + "/model_best.pt")
                        torch.save(best_ema_state, save_path + "/ema_best.pt")
                elif current_iteration >= int(early_stopping_min_updates):
                    stale_validation_checks += 1
                metric_label = (
                    "callback metric"
                    if validation_metric_fn is not None
                    else "EMA velocity loss moving average"
                )
                print(
                    f"Aligned-validation {metric_label} at update {current_iteration}: "
                    f"{selection_metric:.6f}; best={best_selection_metric:.6f} "
                    f"at {best_selection_iteration}."
                )
                should_stop = (
                    bool(early_stopping)
                    and current_iteration >= int(early_stopping_min_updates)
                    and stale_validation_checks >= int(early_stopping_patience)
                )


            if (i + 1) % save_freq == 0 and save_path is not None:
                save_chkpt = save_path + f"/checkpoints/model_{i+1}.pt"
                torch.save(self.net.state_dict(), save_chkpt)
                save_opt = save_path + f"/checkpoints/optimizer_{i+1}.pt"
                torch.save(optimizer.state_dict(), save_opt)
                save_ema = save_path + f"/checkpoints/ema_{i+1}.pt"
                torch.save(self.vel_ema.ema_model.state_dict(), save_ema)
            if should_stop:
                stopped_iteration = current_iteration
                print(
                    f"Early stopping at update {stopped_iteration}; restoring aligned-objective-best "
                    f"checkpoint from update {best_selection_iteration}."
                )
                break

        if best_net_state is not None:
            self.net.load_state_dict(best_net_state)
            self.vel_ema.ema_model.load_state_dict(best_ema_state)
        if stopped_iteration is None:
            stopped_iteration = len(train_loss_history)
        self.selection_metric_updates_ = selection_metric_updates
        self.selection_metric_values_ = selection_metric_values
        self.best_selection_metric_ = (
            None if not np.isfinite(best_selection_metric) else float(best_selection_metric)
        )
        self.best_selection_iteration_ = best_selection_iteration
        self.stopped_iteration_ = stopped_iteration
        self.stop_reason_ = (
            "early_stopping" if stopped_iteration < int(n_iters) else "maximum_updates"
        )
        # Release cached GPU memory.
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        return train_loss_history, test_loss_history, test_loss_moving_avg_list
