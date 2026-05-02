clc
tic
load COIL100.mat
rng('default')

% Parameters
N = 100;   % total number of classes
nk = 20;   % number of classes to select
m1 = 72;   % number of images per class

% Select samples and normalize
[feank, gndnk] = select_sample(fea, gnd, N, nk, m1);
fea1 = im2double(feank); % normalize features to [0, 1]
gnd1 = gndnk;            % class labels adjusted to 1-10 instead of 0-9

fea1 = im2double(fea(1:1440,:));
gnd1 = im2double(gnd(1:1440,:));
fea1 = NormalizeFea(fea1);

% Tensor ranks
r1 = 20;
r2 = 5;
r3 = 20;

X = fea1';
C = 20;  % number of clusters

% Algorithm options
opt = [];
opt.Maxiter = 100;
opt.alpha = 1000;
opt.beta = 0.04;
opt.gamma = 1;
opt.k = C;

NKN = 20; % number of neighbor selections
iter = 10; % number of iterations

% Initialize metrics
MIGNTri = zeros(iter, NKN);
ACGNTri = zeros(iter, NKN);
ARI = zeros(iter, NKN); 
Fscore = zeros(iter, NKN); 

for j4 = 1:iter
    [n3, n1n2] = size(fea1);
    TY = reshape(fea1', [sqrt(n1n2), sqrt(n1n2), n3]); % reshape to tensor

    % Graph initialization
    options = [];
    options.NeighborMode = 'KNN';
    options.k = 8;
    options.WeightMode = 'HeatKernel';
    options.t = 1;
    W = constructW(fea1, options); % construct adjacency graph

    % Initialize core tensor
    core = tensor(rand(r1, r2, r3), [r1 r2 r3]); 
    [U, core, err] = GLNTD(TY, opt, W, core); % run GLNTD algorithm
    H = U{1,3};

    nClass = C;
    for j5 = 1:NKN
        labelgnmf = kmeans(H, nClass);      % clustering
        result = ClusteringMeasure(gnd1, labelgnmf);

        % Store results
        ACGNTri(j4, j5) = result(1);        % Accuracy
        MIGNTri(j4, j5) = result(2);        % NMI
        ARI(j4, j5) = adjusted_rand_index(gnd1, labelgnmf);
        [f_val, ~, ~] = f_score(gnd1, labelgnmf);
        Fscore(j4, j5) = f_val;
    end
end

% Compute mean and std of metrics
acc = mean(ACGNTri, "all");
nmi = mean(MIGNTri, "all");
ari_mean = mean(ARI, "all");  
fscore_mean = mean(Fscore, "all");  
acc_std = std(ACGNTri(:));
nmi_std = std(MIGNTri(:));
ari_std = std(ARI(:));  
fscore_std = std(Fscore(:)); 

T = toc;

% Save results
kresult1 = [acc, acc_std, nmi, nmi_std, ari_mean, ari_std, fscore_mean, fscore_std, T];