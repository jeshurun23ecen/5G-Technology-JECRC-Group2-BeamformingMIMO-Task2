clc; clear; close all;
disp('=== 5G Massive MIMO Beamforming Project ===');
if ~exist('results','dir'), mkdir('results'); end

disp('Task A: DNN Beamforming...');
dnn_beam();

disp('Task B: MIMO Comparison...');
mimo_sim();

disp('Task C: RL Beam Selection...');
rl_beam();

disp('Done! Check /results for all 5 plots.');

%% ── LOCAL FUNCTIONS ───────────────────────────────────────────────────────

function H = gen_channel(Nt, Nr, num_users)
H = zeros(Nr, Nt, num_users);
for u = 1:num_users
    H(:,:,u) = (randn(Nr,Nt) + 1j*randn(Nr,Nt)) / sqrt(2);
end
end

function dnn_beam()
Nt=64; Nr=4; N=3000; B=16;
if ~exist('results','dir'), mkdir('results'); end

X = zeros(N, Nt*2); Y = zeros(N,1);
for i = 1:N
    h = gen_channel(Nt,Nr,1);
    h = h(:,:,1);
    g = zeros(1,B);
    for b = 1:B
        w = exp(1j*pi*(0:Nt-1)'*cos((b-1)*pi/B)) / sqrt(Nt);
        g(b) = norm(h*w)^2;
    end
    X(i,:) = [real(h(1,:)) imag(h(1,:))];
    [~,Y(i)] = max(g);
end

sp = floor(0.8*N);
X_train = X(1:sp,:);       Y_train = categorical(Y(1:sp));
X_val   = X(sp+1:end,:);   Y_val   = categorical(Y(sp+1:end));

layers = [
    featureInputLayer(Nt*2)
    fullyConnectedLayer(128)
    batchNormalizationLayer
    reluLayer
    fullyConnectedLayer(64)
    reluLayer
    fullyConnectedLayer(B)
    softmaxLayer
    classificationLayer];

opts = trainingOptions('adam', ...
    'MaxEpochs', 30, ...
    'MiniBatchSize', 64, ...
    'ValidationData', {X_val, Y_val}, ...
    'Verbose', false, ...
    'Plots', 'none');

[net, info] = trainNetwork(X_train, Y_train, layers, opts);

acc = mean(classify(net, X_val) == Y_val) * 100;
fprintf('DNN Accuracy: %.1f%%\n', acc);

figure;
plot(info.TrainingLoss, 'b', 'LineWidth', 1.5); hold on;
plot(info.ValidationLoss, 'r--', 'LineWidth', 1.5);
legend('Train','Validation');
title('DNN Training Loss');
xlabel('Iteration'); ylabel('Loss');
grid on;
saveas(gcf, 'results/dnn_loss.png'); close;

figure;
bar([acc, 100-acc]);
set(gca, 'XTickLabel', {'Correct','Wrong'});
title('Beam Prediction Accuracy');
ylabel('Percentage (%)');
grid on;
saveas(gcf, 'results/dnn_accuracy.png'); close;
fprintf('Task A done.\n');
end

function mimo_sim()
Nt=64; Nr=4; K=4; B=16; trials=100;
SNR_dB = -10:5:30;
SNR    = 10.^(SNR_dB/10);
if ~exist('results','dir'), mkdir('results'); end

W = cell(1,B);
for b = 1:B
    W{b} = exp(1j*pi*(0:Nt-1)'*cos((b-1)*pi/B)) / sqrt(Nt);
end

C_ai   = zeros(size(SNR));
C_mrt  = zeros(size(SNR));
C_rand = zeros(size(SNR));

for s = 1:length(SNR)
    for t = 1:trials
        H = gen_channel(Nt, Nr, K);
        for u = 1:K
            h = H(:,:,u);

            % AI codebook beam
            g = zeros(1,B);
            for b = 1:B
                g(b) = norm(h*W{b})^2;
            end
            [~,bi] = max(g);
            C_ai(s) = C_ai(s) + log2(1 + SNR(s)*norm(h*W{bi})^2/K) / K;

            % MRT beamforming
            hh = h';
            w_m = hh(:,1) / norm(hh(:,1));
            C_mrt(s) = C_mrt(s) + log2(1 + SNR(s)*norm(h*w_m)^2/K) / K;

            % Random beamforming
            w_r = randn(Nt,1) + 1j*randn(Nt,1);
            w_r = w_r / norm(w_r);
            C_rand(s) = C_rand(s) + log2(1 + SNR(s)*norm(h*w_r)^2/K) / K;
        end
    end
    C_ai(s)   = C_ai(s)   / trials;
    C_mrt(s)  = C_mrt(s)  / trials;
    C_rand(s) = C_rand(s) / trials;
end

figure;
plot(SNR_dB, C_ai,   'b-o', 'LineWidth', 2); hold on;
plot(SNR_dB, C_mrt,  'r-s', 'LineWidth', 2);
plot(SNR_dB, C_rand, 'k--^','LineWidth', 2);
legend('AI Codebook','MRT','Random');
xlabel('SNR (dB)');
ylabel('Spectral Efficiency (bps/Hz)');
title('Conventional vs AI Beamforming');
grid on;
saveas(gcf, 'results/snr_comparison.png'); close;
fprintf('Task B done.\n');
end

function rl_beam()
Nt=64; Nr=4; B=16; EP=300; steps=40;
alpha=0.1; gamma=0.9; eps=1.0; eps_min=0.05; decay=0.99;
SNR=100;
if ~exist('results','dir'), mkdir('results'); end

W = cell(1,B);
for b = 1:B
    W{b} = exp(1j*pi*(0:Nt-1)'*cos((b-1)*pi/B)) / sqrt(Nt);
end

Q = zeros(B,B);
rewards = zeros(1,EP);

for ep = 1:EP
    H = gen_channel(Nt,Nr,1);
    h = H(:,:,1);
    g = zeros(1,B);
    for b = 1:B
        g(b) = norm(h*W{b})^2;
    end
    [~,st] = max(g);
    R = 0;

    for i = 1:steps
        if rand < eps
            ac = randi(B);
        else
            [~,ac] = max(Q(st,:));
        end

        r = log2(1 + SNR * norm(h*W{ac})^2);

        H2 = gen_channel(Nt,Nr,1);
        h  = 0.9*h + 0.1*H2(:,:,1);

        g2 = zeros(1,B);
        for b = 1:B
            g2(b) = norm(h*W{b})^2;
        end
        [~,st2] = max(g2);

        Q(st,ac) = Q(st,ac) + alpha*(r + gamma*max(Q(st2,:)) - Q(st,ac));
        st = st2;
        R  = R + r;
    end

    rewards(ep) = R / steps;
    eps = max(eps * decay, eps_min);
end

figure;
plot(rewards, 'b', 'LineWidth', 1, 'Color', [0 0.4 0.8]); hold on;
plot(movmean(rewards,15), 'r', 'LineWidth', 2);
legend('Raw Reward','Smoothed');
xlabel('Episode');
ylabel('Avg Reward (bps/Hz)');
title('RL Beam Selection Learning Curve');
grid on;
saveas(gcf, 'results/rl_reward.png'); close;

figure;
imagesc(Q); colorbar; colormap('hot');
xlabel('Action (Beam Index)');
ylabel('State (Beam Index)');
title('Learned Q-Table');
saveas(gcf, 'results/rl_qtable.png'); close;
fprintf('Task C done.\n');
end