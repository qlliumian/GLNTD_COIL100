function ari = adjusted_rand_index(true_labels, pred_labels)
% 计算调整兰德指数（ARI）
% true_labels: 真实标签
% pred_labels: 预测标签

% 确保是列向量
true_labels = true_labels(:);
pred_labels = pred_labels(:);

% 获取类别数量
n = length(true_labels);
true_classes = unique(true_labels);
pred_classes = unique(pred_labels);
n_true = length(true_classes);
n_pred = length(pred_classes);

% 构建列联表
contingency = zeros(n_true, n_pred);
for i = 1:n_true
    for j = 1:n_pred
        contingency(i,j) = sum((true_labels == true_classes(i)) & (pred_labels == pred_classes(j)));
    end
end

% 计算行和、列和
row_sum = sum(contingency, 2);
col_sum = sum(contingency, 1);

% 计算各种组合数
n_ij = sum(contingency(:).*(contingency(:)-1)/2);
a_i = sum(row_sum.*(row_sum-1)/2);
b_j = sum(col_sum.*(col_sum-1)/2);

% 计算ARI
index = n_ij;
expected_index = a_i * b_j / (n*(n-1)/2);
max_index = (a_i + b_j) / 2;

if max_index - expected_index == 0
    ari = 1;
else
    ari = (index - expected_index) / (max_index - expected_index);
end
end