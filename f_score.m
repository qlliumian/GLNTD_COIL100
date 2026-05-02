function [f_score, precision, recall] = f_score(true_labels, pred_labels)
% 计算F-score、Precision和Recall
% true_labels: 真实标签
% pred_labels: 预测标签

true_labels = true_labels(:);
pred_labels = pred_labels(:);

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

% 计算Precision和Recall
precision = zeros(n_true, 1);
recall = zeros(n_true, 1);

for i = 1:n_true
    for j = 1:n_pred
        if contingency(i,j) > 0
            % Precision = TP / (TP + FP)
            precision_i = contingency(i,j) / sum(contingency(:,j));
            % Recall = TP / (TP + FN)
            recall_i = contingency(i,j) / sum(contingency(i,:));
            
            precision(i) = max(precision(i), precision_i);
            recall(i) = max(recall(i), recall_i);
        end
    end
end

% 计算F-score (F1-score)
f_score = 2 * mean(precision) * mean(recall) / (mean(precision) + mean(recall));
end