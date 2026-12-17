function exp_ablation(ip, seeds, tag)
% EXP_ABLATION  Comparisons that separate where the gain comes from (Table
% of ablations): on the test part, for each seed,
%   adm     the selected S2 model as an admission filter only, b2 evicts
%   full    the selected S2 model, admitting and evicting
%   mk      the Markov prefetch rule (successors seen at least twice) as S3,
%           behind the baseline b2 and behind the selected S2 model
%   s3      the S3 model of the hit-ratio-oriented pipeline behind the S2 model
% Requires results/res2<tag>_C<ip>_seed<s>.mat from exp_platform2.
if nargin < 3, tag = ''; end
P = params_default();
if strcmp(tag, 'mt')
  tf = '../data/trace_mt.mat'; S = load('results/results_b2_mt.mat'); P.modeldir = '../models/mt/'; P.theta3 = 0.10;
else
  tf = '../data/trace_s1p.mat'; S = load('results/results_b2.mat');
end
b2 = S.b2; S_ = load(tf); tr = S_.tr;
kt = find(tr.t >= tr.Tva); C = P.Cfrac*sum(tr.s(unique(tr.f(kt)))); smean = mean(tr.s(tr.f));
seg = [tr.Tva - 4*3600, tr.Tva, tr.Tend];
out = struct('seeds', seeds, 'runs', {{}});
for seed = seeds
  [WM, pfs] = load_all(P, seed); pf = pfs{ip};
  Q = load(sprintf('results/res2%s_C%d_seed%d.mat', tag, ip, seed)); O = Q.O;
  s2 = O.best{2}; if strcmp(s2, 'b'), s2 = 's2_mlp_s'; end
  s3 = O.combH{3}; if strcmp(s3, 'b'), s3 = 's3_mlp_s'; end
  cf = struct('name', {'base','adm','full','mk_base','mk_s2','s3_s2'}, ...
              'impl', {{'b','b','b','b'}, {'b',s2,'b','b'}, {'b',s2,'b','b'}, {'b','b','mk','b'}, {'b',s2,'mk','b'}, {'b',s2,s3,'b'}}, ...
              'mode', {'full','adm','full','full','full','full'});
  rr = struct();
  for a = 1:numel(cf)
    [Nh, ok] = nh_for(cf(a).impl, pf, P, C, smean); if ~ok, continue; end
    R = run_sim(tr, P, struct('impl', {cf(a).impl}, 's2base', b2, 'C', C, 's2mode', cf(a).mode), pf, WM, seg, Nh, struct());
    rr.(cf(a).name) = struct('H', R.H, 'HB', R.HB, 'D', R.D, 'Esys', R.Esys, 'EEN', R.EEN, 'Elink', R.Elink, ...
        'bytesB', R.bytesB, 'Spf', R.Spf, 'Nh', Nh, 'impl', {cf(a).impl}, 'Ccpu', R.Ccpu, 'Cnpu', R.Cnpu, 'Nwk', R.Nwk);
    fprintf('C%d%s seed %d %-8s H=%.4f Esys=%.1f\n', ip, tag, seed, cf(a).name, R.H, R.Esys);
  end
  out.runs{end+1} = rr;
end
save(sprintf('results/abl2%s_C%d.mat', tag, ip), 'out', '-v7');
end
