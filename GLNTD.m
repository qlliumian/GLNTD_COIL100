function [U, core, err] = GLNTD(TY, opt, W, core)
%GLNTD_matlab  Globally and Locally Constrained NTD
%
%   [U, core, err] = GLNTD_matlab(TY, opt, W, core)
%
%   Input:
%       TY      : input nonnegative tensor, tensor type or numeric array
%       opt     : parameter structure
%                 opt.Maxiter : maximum iteration number
%                 opt.alpha   : local graph regularization parameter
%                 opt.beta    : global structure regularization parameter
%                 opt.gamma   : orthogonality regularization parameter
%       W       : similarity matrix for local graph regularization
%       core    : initial core tensor
%
%   Output:
%       U       : factor matrices, U{1}=A1, U{2}=A2, U{3}=A3
%       core    : learned core tensor
%       err     : objective function values

    %% ===================== parameters =====================
    Maxiter = opt.Maxiter;
    alpha   = opt.alpha;
    beta    = opt.beta;
    gamma   = opt.gamma;

    %% ===================== tensor size =====================
    [I1, I2, I3] = size(TY);

    if isa(core, 'tensor')
        J = size(double(core));
    else
        core = tensor(core);
        J = size(double(core));
    end

    J1 = J(1);
    J2 = J(2);
    J3 = J(3);

    %% ===================== unfold input tensor =====================
    X1 = double(tenmat(TY, 1));
    X2 = double(tenmat(TY, 2));
    X3 = double(tenmat(TY, 3));

    %% ===================== construct D, L, E, M =====================
    D = diag(sum(W, 2));
    L = D - W;

    e  = ones(I3, 1);
    C  = eye(I3) - (1 / I3) * (e * e');
    E3 = (1 / I3) * (e * e');
    M  = -C;

    %% ===================== initialize factor matrices =====================
    rng('default');

    U1 = rand(I1, J1);
    U2 = rand(I2, J2);
    U3 = rand(I3, J3);

    % Avoid exact zeros
    U1 = max(U1, eps);
    U2 = max(U2, eps);
    U3 = max(U3, eps);

    %% ===================== initial core unfoldings =====================
    C1 = double(tenmat(core, 1));
    C2 = double(tenmat(core, 2));
    C3 = double(tenmat(core, 3));

    %% ===================== initial objective =====================
    U = {U1, U2, U3};
    TTX = ttensor(core, U);
    Xhat = full(TTX);

    err = zeros(Maxiter + 1, 1);

    err(1) = norm(double(TY) - double(Xhat), 'fro')^2 ...
           + alpha * trace(U3' * L * U3) ...
           + beta  * trace(U3 * U3' * M * U3 * U3') ...
           + gamma * norm(U3' * U3 - eye(J3), 'fro')^2;

    %% ===================== main loop =====================
    for iter = 1:Maxiter

        %% ---------- update A^(1), namely U1 ----------
        T2 = U2' * U2;
        T3 = U3' * U3;

        numerator_U1 = X1 * kron(U3, U2) * C1';
        denominator_U1 = U1 * C1 * kron(T3, T2) * C1';

        U1 = U1 .* numerator_U1 ./ max(denominator_U1, eps);
        U1 = max(U1, eps);

        %% ---------- update A^(2), namely U2 ----------
        T1 = U1' * U1;
        T3 = U3' * U3;

        numerator_U2 = X2 * kron(U3, U1) * C2';
        denominator_U2 = U2 * C2 * kron(T3, T1) * C2';

        U2 = U2 .* numerator_U2 ./ max(denominator_U2, eps);
        U2 = max(U2, eps);

        %% ---------- update A^(3), namely U3 ----------
        T1 = U1' * U1;
        T2 = U2' * U2;

        R = U3 * U3' * U3;

        numerator_U3 = X3 * kron(U2, U1) * C3' ...
                     + alpha * W * U3 ...
                     + 2 * beta * R ...
                     + 2 * gamma * U3;

        denominator_U3 = U3 * C3 * kron(T2, T1) * C3' ...
                       + alpha * D * U3 ...
                       + beta * E3 * R ...
                       + beta * U3 * U3' * E3 * U3 ...
                       + 2 * gamma * R;

        U3 = U3 .* numerator_U3 ./ max(denominator_U3, eps);
        U3 = max(U3, eps);

        %% ---------- update core tensor G ----------
        U_transpose = {U1', U2', U3'};
        TX = ttensor(tensor(TY), U_transpose);
        TX = tensor(TX);

        UU = {U1' * U1, U2' * U2, U3' * U3};
        TS = ttensor(core, UU);
        TS = tensor(TS);

        S = double(core) .* double(TX) ./ max(double(TS), eps);
        S = max(S, eps);

        core = tensor(S);

        %% ---------- refresh core unfoldings ----------
        C1 = double(tenmat(core, 1));
        C2 = double(tenmat(core, 2));
        C3 = double(tenmat(core, 3));

        %% ---------- compute objective ----------
        U = {U1, U2, U3};
        TTX = ttensor(core, U);
        Xhat = full(TTX);

        rec_error = norm(double(TY) - double(Xhat), 'fro')^2;
        local_term = alpha * trace(U3' * L * U3);
        global_term = beta * trace(U3 * U3' * M * U3 * U3');
        orth_term = gamma * norm(U3' * U3 - eye(J3), 'fro')^2;

        err(iter + 1) = rec_error + local_term + global_term + orth_term;

        fprintf('Iter %d: obj = %.6e, rec = %.6e\n', ...
                iter, err(iter + 1), rec_error);

    end

    %% ===================== output =====================
    U = {U1, U2, U3};

end