function [feank,gndnk] = select_sample(fea, gnd, N, k, m)
% SELECT_SAMPLE Selects sample points from specified classes
%
% INPUTS:
%   fea - feature matrix (samples x features)
%   gnd - class labels for all samples
%   N   - total number of classes
%   k   - number of classes to select
%   m   - number of samples to select per class
%
% OUTPUTS:
%   feank - selected feature samples (averaged)
%   gndnk - corresponding class labels

% Randomly select k classes from 0 to N-1
a = randperm(N, k) - 1;

row = m * k;
gndnk = zeros(row, 1);  % output label array
co = size(fea, 2);      % number of features
feank = zeros(m*k, co); % output feature array

d = zeros(N, 1);        % indicator for class presence
ldx = zeros(N+1, 1);    % stores first index of each class
b = zeros(k, m);        % temporary index storage

% Find the first occurrence of each class in gnd
for i = 1:N
    [d(i), ldx(i)] = max(gnd == (i-1));
end
ldx(N+1) = 70001; % end index placeholder (can be adjusted)

% Number of available samples per selected class
H = ldx(a+2) - ldx(a+1);   
mh = floor(H / m);  % number of samples per average

for i = 1:k
    b(i,:) = sort(randperm(H(i), m)); % randomly select m indices
    for j = 1:m
        x = (ldx(a(i)+1) - 1) + b(i,j);   % starting index
        y = (ldx(a(i)+1) - 1) + b(i,j) + mh(i); % ending index
        if y > size(fea,1)
            y = size(fea,1);  % ensure y does not exceed dataset
        end
        % Average selected rows and store in output
        feank(m*(i-1)+j, :) = mean(fea(x:y, :), 1);
        gndnk(m*(i-1)+j, 1) = gnd(x, 1);
    end
end