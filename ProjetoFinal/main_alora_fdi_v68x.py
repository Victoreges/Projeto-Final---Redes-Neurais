"""ALoRa-FDI V6.8X — consolidação, inferência operacional e perfil pareado da Q3/P1."""

from __future__ import annotations

import argparse
import re
import tempfile
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from alora_core import (
    ALoRaFiveQuantilePredictor, binary_metrics, score_loader, set_seed, train_model,
)
from classifiers import chronological_blocks, fpr_budget_threshold
from improvements import relative_floor
from n_refinement import selective_metrics
from o_refinement import O_METHODS, regime_features
from p_refinement import P_METHODS, fit_p_candidates
from q_refinement import Q_METHODS, immediate_post_mask, fit_q_candidates
from r_validation import POLICIES, enforce_nonnegative, attack_audit, stratified_detection, stratified_channel
from decision_stage import Candidate, fit_g1_members
from ensemble_calibration import ENSEMBLE_MEMBERS, G_METHODS, fit_equal_ensemble
from features import (
    fit_quantile_reference, fit_five_reference, five_diagnostics, interval_diagnostics,
)
from pipeline import (
    FEATURES, WEIGHT_CONFIGS, PredictiveMeterDataset, array_digest,
    attack_reference_scale, build_attack_structure_diagnostic, classification_counts,
    discover_meter_paths, evaluate_localization, fit_empirical_tail_model,
    inject_fdi, inject_mixed_validation_fdi, load_meter, make_loader, mean_or_nan,
    meter_seed_offset, parse_float_list, parse_int_list, parse_str_list, read_approved_meter_ids,
    parse_weight_configs, split_rank_statistics,
)
from robust_training import RobustHistoryDataset
from s_validation import select_cohort, DEVELOPMENT_IDS, available_eligible_ids
from t_validation import TRAIN_OFFSETS, S_COHORT, training_seeds, validate_training_offsets, validate_cohort
from training_timing import FitTimer, export_timing, format_duration
from w_cost import (BASE_METHODS, methods_for, predictor_condition, CostTimer, profile, operational_features)
from x_operational import optimize_candidates, save_bundle, load_bundle, infer_csv, assert_equivalent
from resumo_resultados import print_summary

TRAIN_MAGNITUDES = "0.02,0.05,0.10,0.20"
DEFAULT_TEST_MAGNITUDES = TRAIN_MAGNITUDES
MAX_TEST_MAGNITUDE = 0.20

def eligible_meter_count(args):
    """Limite calculado da triagem fornecida, sem abrir os CSVs do dataset."""
    approved = set(read_approved_meter_ids(Path(args.approved_meters_file)))
    return len(approved - DEVELOPMENT_IDS - set(parse_str_list(args.extra_excluded_meter_ids) or ()))


def available_meter_ids(args):
    approved = set(read_approved_meter_ids(Path(args.approved_meters_file)))
    eligible = sorted(approved - DEVELOPMENT_IDS - set(parse_str_list(args.extra_excluded_meter_ids) or ()))
    return available_eligible_ids(Path(args.data_dir), eligible)


def validate_test_selection(args):
    maximum = eligible_meter_count(args)
    if not 1 <= args.n_meters <= maximum:
        raise ValueError(f"Escolha entre 1 e {maximum} medidores elegíveis da lista de aprovados.")
    magnitudes = parse_float_list(args.magnitudes)
    counts = parse_int_list(args.attacked_counts)
    if not magnitudes or len(set(magnitudes)) != len(magnitudes) or not all(np.isfinite(x) and 0 < x <= MAX_TEST_MAGNITUDE for x in magnitudes):
        raise ValueError("Magnitudes únicas, maiores que 0 e até 0.20 (20%).")
    if not counts or len(set(counts)) != len(counts) or not all(1 <= x <= 3 for x in counts):
        raise ValueError("Cardinalidades únicas entre 1 e 3.")

def _ask_valid(prompt, parse):
    """Só avança após validar a resposta desta pergunta."""
    while True:
        try:
            return parse(input(prompt).strip())
        except ValueError as exc:
            print(f"Entrada inválida: {exc} Tente novamente.")


def _interactive_list(text, token_pattern, error):
    # Separadores: vírgula (com espaços opcionais) ou espaços.
    # Não descarta itens vazios, nem aceita parênteses ou outros símbolos.
    if not re.fullmatch(rf"{token_pattern}(?:(?:\s*,\s*|\s+){token_pattern})*", text):
        raise ValueError(error)
    return re.split(r"\s*,\s*|\s+", text)


def configure_interactive(args):
    if args.mode != "evaluate":
        raise ValueError("--interactive é exclusivo do modo evaluate.")
    available = available_meter_ids(args)
    maximum = len(available)
    if maximum < 1:
        raise ValueError("Nenhum CSV de medidor elegível na pasta local. Consulte o README.")
    default_n = min(args.n_meters, maximum) if args.n_meters == 20 else args.n_meters
    print(f"Medidores elegíveis na lista: {eligible_meter_count(args)} | disponíveis localmente: {maximum}.")
    if not set(S_COHORT) <= set(available):
        print("Aviso: faltam medidores da coorte original; a avaliação será personalizada.")
    print("\nConfiguração da avaliação (Enter mantém o valor mostrado).")
    print("Referência: treinamento e avaliação de 20 SMs com 4 magnitudes levaram aproximadamente 1 h "
          "(52 min : 53 seg, GPU RTX 3070 Laptop). Quanto mais SMs, maior o tempo de execução.")
    print("Padrão de teste: 20 SMs e 4 magnitudes (2, 5, 10, 20%).")
    print("Para reproduzir o artigo (T0), selecione 20 SMs, magnitudes 2, 5, 10, 20 e k = 1, 2, 3.")

    def parse_n(text):
        if text and not re.fullmatch(r"[0-9]+", text):
            raise ValueError(f"Digite um número inteiro de 1 a {maximum}, por exemplo, 5.")
        n = int(text) if text else default_n
        if not 1 <= n <= maximum:
            raise ValueError(f"Digite um número inteiro de 1 a {maximum}.")
        return n

    def parse_mags(text):
        message = ("Digite porcentagens numéricas maiores que 0 e até 20, sem repetir, "
                   "sem sinal %, com ponto decimal e separadas por espaço ou vírgula. Ex.: 2, 5, 10, 20.")
        if text:
            tokens = _interactive_list(text, r"[0-9]+(?:\.[0-9]+)?", message)
            values = [float(x) / 100 for x in tokens]
            if not all(np.isfinite(x) and 0 < x <= MAX_TEST_MAGNITUDE for x in values):
                raise ValueError(message)
            # Mesmo formato de conversão da versão anterior.
            result = ",".join(format(x, ".15g") for x in values)
        else:
            result = args.magnitudes
        try:
            values = parse_float_list(result)
        except ValueError:
            raise ValueError(message) from None
        if (not values or len(set(values)) != len(values) or
                not all(np.isfinite(x) and 0 < x <= MAX_TEST_MAGNITUDE for x in values)):
            raise ValueError(message)
        return result

    def parse_counts(text):
        message = ("Digite 1, 2 ou 3, sem repetir, separados por espaço ou vírgula, "
                   "sem parênteses. Ex.: 1, 2, 3.")
        if text:
            tokens = _interactive_list(text, r"[123]", message)
            result = ",".join(tokens)
        else:
            result = args.attacked_counts
        try:
            values = parse_int_list(result)
        except ValueError:
            raise ValueError(message) from None
        if not values or len(set(values)) != len(values) or not all(1 <= x <= 3 for x in values):
            raise ValueError(message)
        return result

    trial = argparse.Namespace(**vars(args))
    trial.n_meters = _ask_valid(
        f"Quantidade de smart meters (inteiro de 1 a {maximum}; ex.: 5) [{default_n}]: ", parse_n)
    try:
        default_mags = ', '.join(f'{100*x:g}' for x in parse_float_list(args.magnitudes))
    except ValueError:
        default_mags = f"inválido: {args.magnitudes}"
    trial.magnitudes = _ask_valid(
        "Magnitudes de ataque em % (maior que 0 e até 20; sem %; ponto decimal; "
        f"separe por espaço ou vírgula; ex.: 2, 5, 10, 20) [{default_mags}]: ", parse_mags)
    trial.attacked_counts = _ask_valid(
        "Grandezas atacadas simultaneamente (1, 2 ou 3; separe por espaço ou vírgula; "
        f"sem parênteses; ex.: 1, 2, 3) [{args.attacked_counts}]: ", parse_counts)
    validate_test_selection(trial)
    vars(args).update(vars(trial))
    print("Configuração validada.")


def is_full_evaluation(args, ids):
    return (not args.quick and tuple(ids) == S_COHORT and
            set(parse_float_list(args.magnitudes)) == set(parse_float_list(TRAIN_MAGNITUDES)) and
            set(parse_int_list(args.attacked_counts)) == {1,2,3})


def predictor_conditions():
    return [(0.025, "equal", 0.30)]


# =============================================================================
# 1. Configuração e partições cronológicas
# =============================================================================

KEYS = ["meter_id", "window_size_total", "lambda_reg", "weight_config",
        "history_corruption_rate", "t_train_seed_offset", "attack_type", "magnitude", "n_attacked", "r_attack_policy", "r_seed_offset"]
CONFIG_KEYS = KEYS[:6]
REFERENCE_METHOD_NAMES = (*ENSEMBLE_MEMBERS, G_METHODS[0])
FIXED_DETECTOR_METHODS = ("N1_g1_local", O_METHODS[1])
METHOD_NAMES = BASE_METHODS
HASHES = ["scenario_sha256", "initial_weights_sha256", "split_sha256",
          "train_windows_sha256", "val_clean_windows_sha256",
          "classifier_train_sha256", "val_attack_sha256",
          "history_corruption_plan_sha256", "history_corruption_mask_sha256"]


def make_datasets(args, meter, window):
    """Preserva as partições, os ataques e as sementes da V6.8D."""
    offset = meter_seed_offset(meter.meter_id)
    blocks = chronological_blocks(len(meter.raw))
    tr, ref, clf, cal, te = blocks
    raw, ts = meter.raw, meter.timestamps
    scaler = StandardScaler().fit(raw[tr])
    scale = attack_reference_scale(raw[tr])
    magnitudes = parse_float_list(TRAIN_MAGNITUDES)
    ctx = window - 1

    def dataset(sl, attack=None, limit=None):
        observed = raw[sl] if attack is None else attack.data
        ds = PredictiveMeterDataset(
            scaler.transform(observed),
            ts[sl], window,
            event_labels=None if attack is None else attack.event_labels,
            variable_labels=None if attack is None else attack.variable_labels,
            max_windows=limit,
        )
        ds.regime_raw = observed
        return ds

    def mixed(sl, seed_offset):
        return inject_mixed_validation_fdi(
            raw[sl], magnitudes, args.attack_fraction, args.episode_len,
            scale, args.attack_type, args.seed + offset + seed_offset + window, ctx,
        )

    train = dataset(tr, limit=args.max_train_windows)
    reference = dataset(ref, limit=args.max_val_windows)
    ca, fa = mixed(cal, 1000), mixed(clf, 5000)
    calds = dataset(cal, ca, args.max_val_windows)
    fitds = dataset(clf, fa, args.max_val_windows)
    if min(map(len, (train, reference, calds, fitds))) < 2:
        raise ValueError("Bloco sem janelas suficientes.")

    common = {
        "meter_id": meter.meter_id,
        "window_size_total": window,
        "context_len": ctx,
        "prediction_mode": "quantile5",
        "train_seed": args.seed + offset + window,
        "split_policy": "60_10_10_5_15",
        "split_sha256": array_digest(np.array([s.start for s in blocks] + [te.stop]), ts.asi8),
        "train_windows_sha256": array_digest(train.starts),
        "val_clean_windows_sha256": array_digest(reference.starts),
        "classifier_train_sha256": array_digest(fa.data, fa.event_labels, fa.variable_labels, fitds.starts),
        "val_attack_sha256": array_digest(ca.data, ca.event_labels, ca.variable_labels, calds.starts),
        "n_classifier_train_targets": len(fitds),
        "n_calibration_targets": len(calds),
    }
    for name, sl in zip(("train", "reference", "classifier", "calibration", "test"), blocks):
        common[f"split_{name}_start_index"] = sl.start
        common[f"split_{name}_end_index_exclusive"] = sl.stop
    return common, blocks, scaler, scale, dataset, (train, reference, fitds, calds), fa.magnitude[fitds.starts + ctx]


# =============================================================================
# 2. Treinamento do Transformer (uma vez por configuração e medidor)
# =============================================================================


def fit_predictor(args, timer, meta, datasets, scaler, scale, device, temp):
    train, reference, _, _ = datasets
    seed = meta["train_seed"]
    rate = meta["history_corruption_rate"]
    weights = WEIGHT_CONFIGS[meta["weight_config"]]
    ctx = meta["context_len"]
    magnitudes = parse_float_list(TRAIN_MAGNITUDES)
    aug = RobustHistoryDataset(train, rate, scaler, scale, magnitudes,
                               meta["t_history_seed"], args.episode_len)
    meta.update(
        history_corruption_count=int(aug.selected.sum()), n_train_windows=len(train),
        history_corruption_actual_rate=float(aug.selected.mean()),
        history_corruption_mask_sha256=array_digest(aug.selected),
        history_corruption_plan_sha256=array_digest(aug.lengths, aug.magnitudes, aug.channels, aug.signs),
        history_corruption_seed=meta["t_history_seed"],
        history_corruption_policy="fixed_nested_window_suffix_relative",
        history_corruption_magnitudes=TRAIN_MAGNITUDES,
        history_corruption_max_length=min(ctx, args.episode_len),
        **{f"weight_{f}": w for f, w in zip(FEATURES, weights)},
    )
    set_seed(seed)
    loader = make_loader(aug, args.batch_size, True)
    model = ALoRaFiveQuantilePredictor(ctx, 3, args.d_model, args.n_heads,
                                       args.e_layers, args.dropout).to(device)
    meta["n_trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    meta["initial_weights_sha256"] = array_digest(
        *[v.detach().cpu().numpy() for v in model.state_dict().values()]
    )
    checkpoint = Path(temp) / "checkpoint.pt"
    history = timer.measure(
        "predictor", "ALoRa-T", train_model, model, loader,
        make_loader(reference, args.batch_size, False), device, args.epochs,
        args.lr, meta["lambda_reg"], args.patience, checkpoint, False, "quantile", 1., weights,
    )
    checkpoint.unlink()
    timer.rows[-1]["epochs_executed"] = len(history)
    best = [h for h in history if h["checkpoint_saved"]][-1]
    meta.update(epochs_executed=len(history), best_epoch=best["epoch"],
                best_val_objective=best["val_clean"], best_train_lowrank=best["lowrank"],
                best_train_prediction=best["prediction"])
    print(f"  Transformer: {len(history)} épocas | "
          f"{format_duration(timer.rows[-1]['elapsed_seconds'])}", flush=True)
    return model


# =============================================================================
# 3. Métricas por cenário e por grandeza
# =============================================================================


def evaluate_candidate(name, candidate, xt, sc, meta, post, positions, budgets, args, strata):
    event, variables, alarm, pred = candidate.predict(xt)
    truth = sc.y_event.astype(bool)
    gated = pred & alarm[:, None]
    y = sc.y_var.astype(bool)
    # Metadados leves para localização; diagnósticos globais ficam no CSV de detecção.
    compact = {k: meta[k] for k in KEYS + HASHES}
    compact.update({k:v for k,v in meta.items() if k.startswith(("s_", "t_", "u_"))})
    compact.update(r_test_seed=meta["r_test_seed"], experiment=candidate.experiment, effective_method=candidate.name,
        source_model=candidate.source_model or candidate.name,
        feature_mode=candidate.mode, decision_policy=candidate.decision,
        event_threshold=candidate.threshold, validation_f1=candidate.validation_f1,
        validation_macro_f1=candidate.validation_macro_f1,
        validation_fpr=candidate.validation_fpr,
        selected_detector=candidate.source_model or candidate.name,
        multitask_alpha=np.nan,
    )
    compact.update({k: v for k, v in candidate.metadata.items() if k.startswith(("g_", "k_", "l_", "n_", "o_", "p_", "q_", "u_"))})
    det = {**meta, **compact, **{k:v for k,v in candidate.metadata.items() if k != "calibration_selective"}, "method": name, "threshold": candidate.threshold,
           **binary_metrics(event, truth, candidate.threshold),
           **{f"event_{k}": v for k, v in classification_counts(truth, alarm).items()},
           "false_positive_rate": mean_or_nan(alarm[~truth]),
           "post_attack_false_positive_rate": mean_or_nan(alarm[post]),
           "n_post_attack_targets": int(post.sum()),
           "alarm_without_assignment_fraction": mean_or_nan(~pred[alarm].any(axis=1))}
    zero, negative, attacked = strata
    det.update(stratified_detection(alarm, zero, negative, attacked))
    for pos in range(1, args.episode_len + 1):
        mask = positions == pos
        det[f"recall_position_{pos}"] = mean_or_nan(alarm[mask])
        det[f"n_position_{pos}"] = int(mask.sum())
        det[f"mae_position_{pos}"] = mean_or_nan(np.abs(sc.residuals[mask]))
        det[f"attacked_channel_mae_position_{pos}"] = mean_or_nan(np.abs(sc.residuals)[mask[:, None] & y])
    for budget, (threshold, calibration_fpr) in budgets.items():
        a = event > threshold
        det[f"threshold_at_calibration_fpr_{budget}pct"] = threshold
        det[f"calibration_fpr_at_budget_{budget}pct"] = calibration_fpr
        det[f"test_fpr_at_budget_{budget}pct"] = mean_or_nan(a[~truth])
        det[f"test_recall_at_budget_{budget}pct"] = mean_or_nan(a[truth])
        det[f"test_f1_at_budget_{budget}pct"] = classification_counts(truth, a)["f1"]

    loc, per_var = evaluate_localization(
        compact, sc, {name: variables},
        {name: (candidate.variable_thresholds, candidate.variable_validation_f1)},
        alarm, {name: pred},
    )
    exact = (gated == y).all(axis=1)
    for k in (1, 2, 3):
        loc[0][f"gated_exact_k{k}"] = mean_or_nan(exact[y.sum(axis=1) == k])
    loc[0]["gated_exact_selective"] = mean_or_nan(
        [loc[0][f"gated_exact_k{k}"] for k in (1, 2) if (y.sum(axis=1) == k).any()]
    )
    loc[0]["gated_macro_f1"] = float(np.mean([r["gated_f1"] for r in per_var]))
    loc[0]["gated_macro_precision"] = float(np.mean([r["gated_precision"] for r in per_var]))
    loc[0]["gated_macro_recall"] = float(np.mean([r["gated_recall"] for r in per_var]))
    loc[0]["alarm_without_assignment_fraction"] = det["alarm_without_assignment_fraction"]
    selective = selective_metrics(y, variables, alarm)
    for j, row in enumerate(per_var):
        row.update(selective[j])
        row.update(stratified_channel(gated[:,j], zero[:,j], negative[:,j], attacked[:,j]))
        row.update({f"calibration_{k}": v for k,v in candidate.metadata["calibration_selective"][j].items()})
        for field in ('fallback', 'n_positive', 'n_negative', 'tpr', 'fpr', 'balanced_accuracy', 'objective'):
            key = f'o_channel_{j}_{field}'
            if key in candidate.metadata:
                row[f'o_calibration_{field}'] = candidate.metadata[key]
        selective_detected = ((y.sum(1) == 1) | (y.sum(1) == 2)) & alarm
        row['gated_selective_detected_tpr'] = mean_or_nan(pred[selective_detected & y[:,j],j])
        row['gated_selective_detected_fpr'] = mean_or_nan(pred[selective_detected & ~y[:,j],j])
        row["gated_false_positive_rate"] = mean_or_nan(gated[~y[:, j], j])
        selective_negative = truth & ~y[:, j]
        row["n_selective_negatives"] = int(selective_negative.sum())
        row["gated_selective_negative_fp"] = int(gated[selective_negative, j].sum())
        row["gated_selective_negative_fpr"] = mean_or_nan(gated[selective_negative, j])
        row["gated_fn_no_event_alarm"] = int((y[:, j] & ~alarm).sum())
        row["gated_fn_with_event_alarm"] = int((y[:, j] & alarm & ~pred[:, j]).sum())
        for pos in range(1, args.episode_len + 1):
            row[f"gated_recall_position_{pos}"] = mean_or_nan(gated[(positions == pos) & y[:, j], j])
    return det, loc[0], per_var


# =============================================================================
# 4. Execução por medidor e configuração
# =============================================================================


def run_meter(args, meter, window, device, temp, timing, train_offset=0):
    common, blocks, scaler, scale, dataset, datasets, fit_magnitudes = make_datasets(args, meter, window)
    common.update(args.cohort_metadata, s_meter_order=args.cohort_ids.index(meter.meter_id) + 1)
    common.update(training_seeds(common["train_seed"], train_offset))
    floor = relative_floor(meter.raw[blocks[0]])
    _, ref, clf, cal, te = blocks
    _, reference, fitds, calds = datasets
    seed = common["t_classifier_seed"]
    ctx = window - 1
    offset = meter_seed_offset(meter.meter_id)
    raw, ts = meter.raw, meter.timestamps
    magnitudes = parse_float_list(args.magnitudes)
    outputs = tuple([] for _ in range(3))

    configurations = predictor_conditions()
    for config_index, (lam, weight, rate) in enumerate(configurations, 1):
        print(f"  Configuração {config_index}/{len(configurations)} | lambda={lam:g} | "
              f"pesos={weight} | históricos={rate:.0%}", flush=True)
        meta = {**common, "lambda_reg": lam, "weight_config": weight,
                "history_corruption_rate": rate, "prediction_loss": "quantile",
                "u_predictor_condition": predictor_condition(lam, rate)}
        timer = CostTimer(timing, meta, device)
        first, start = len(timing), timer.start()
        model = fit_predictor(args, timer, meta, datasets, scaler, scale, device, temp)

        def score(ds, diagnostics=False):
            return score_loader(model, make_loader(ds, args.batch_size, False), device,
                                args.rank_threshold, collect_layer_diagnostics=diagnostics)

        # Diagnósticos adicionais calculados apenas na referência limpa, sem
        # alterar previsões, classificadores, sementes ou dados de calibração.
        clean = score(reference, diagnostics=True)
        fs, cs = map(score, (fitds, calds))
        meta.update(**{f"o_near_zero_threshold_{f}":float(.01*scale[j]) for j,f in enumerate(FEATURES)})
        meta.update(lowrank_enabled=bool(lam > 0), rank_threshold=args.rank_threshold,
                    clean_mean_rank_last=float(clean.rank_score.mean()),
                    clean_mean_rank_layers=float(clean.layer_rank_mean.mean()),
                    clean_mean_geman_layers=float(clean.layer_geman_mean.mean()))
        for layer, (rank, geman) in enumerate(zip(clean.layer_rank_mean, clean.layer_geman_mean), 1):
            meta[f"clean_rank_layer_{layer}"] = float(rank)
            meta[f"clean_geman_layer_{layer}"] = float(geman)
        if not fs.y_event.any() or fs.y_event.all() or not cs.y_event.any() or cs.y_event.all():
            raise ValueError("Blocos supervisionados precisam de eventos normais e atacados.")
        empirical = fit_empirical_tail_model(clean.residuals)
        qref = fit_quantile_reference(clean.quantiles, clean.targets)
        fref = fit_five_reference(clean.quantiles_full, clean.targets)

        def features(sc, timestamps, ds):
            return operational_features(sc, ds.regime_raw, ds.starts, ctx, empirical, qref, fref, scaler, floor, scale)

        xf = features(fs, ts[clf][fitds.starts + ctx], fitds)
        xc = features(cs, ts[cal][calds.starts + ctx], calds)
        candidates = fit_g1_members(args, timer, xf, xc, fs.y_var, cs.y_var, seed)
        ensemble = timer.measure(
            "G_calibration", G_METHODS[0], fit_equal_ensemble,
            candidates, xc, cs.y_var, Candidate,
        )
        candidates[ensemble.name] = ensemble
        candidates.update(fit_p_candidates(args, timer, candidates, xf, xc, fs.y_var, cs.y_var, seed, only_regime=True))
        fit_post = immediate_post_mask(fitds.event_labels.numpy(), ts[clf].asi8, fitds.starts + ctx)
        cal_post = immediate_post_mask(calds.event_labels.numpy(), ts[cal].asi8, calds.starts + ctx)
        q, detector = fit_q_candidates(args, timer, candidates, xf, xc, fs.y_var, cs.y_var,
                                           fit_post, cal_post, seed, expose_weighted=True)
        candidates.update(q)
        for candidate in candidates.values():
            event = candidate.scores(xc)[0]
            candidate.metadata.setdefault('q_cal_post_count', int(cal_post.sum()))
            candidate.metadata.setdefault('q_cal_post_fpr', mean_or_nan((event > candidate.threshold)[cal_post]))
        for candidate in candidates.values():
            e, p, _ = candidate.scores(xc)
            candidate.metadata['calibration_selective'] = selective_metrics(cs.y_var, p, e > candidate.threshold)
        classifier_seconds = sum(r["elapsed_seconds"] for r in timing[first:]
                                 if r["stage"] != "predictor")
        print(f"  Classificadores e calibração: {format_duration(classifier_seconds)}", flush=True)
        clean_diag = {**interval_diagnostics(clean.quantiles, clean.targets, np.zeros_like(clean.targets, bool), qref),
                      **five_diagnostics(clean.quantiles_full, clean.targets, np.zeros_like(clean.targets, bool), fref),
                      "mae": np.abs(clean.residuals).mean(axis=0),
                      "rmse": np.sqrt((clean.residuals ** 2).mean(axis=0))}
        meta.update({f"clean_{n}_{f}": float(a[j]) for n, a in clean_diag.items() for j, f in enumerate(FEATURES)})
        # G1 é controle fixo; diagnósticos não alteram a calibração.
        legacy = {name:candidates[name] for name in methods_for(lam,rate)}
        methods = optimize_candidates(timer,legacy,xc,detector)
        path=Path(args.output_dir)/"models"/f"{meter.meter_id}.joblib"
        size=save_bundle(path,model,methods,scaler,empirical,qref,fref,floor,scale,args,meta)
        restored, bundle=load_bundle(path,device,True)
        for name,c in bundle['methods'].items(): assert_equivalent(methods[name],c,xc)
        for k,v in model.state_dict().items(): torch.testing.assert_close(v,restored.state_dict()[k],rtol=0,atol=0)
        del restored,bundle
        meta['x_bundle_bytes']=size
        if args.mode=='train':
            timer.finish_config(start,first)
            continue
        budgets = {}
        for name, candidate in methods.items():
            cal_scores = candidate.scores(xc)[0]
            budgets[name] = {}
            for fraction in (.05, .1, .2):
                threshold = fpr_budget_threshold(cal_scores, cs.y_event, fraction)
                cal_fpr = mean_or_nan((cal_scores > threshold)[cs.y_event == 0])
                budgets[name][int(fraction * 100)] = (threshold, cal_fpr)

        for typ, mag, k, seed_offset, policy in product(
                parse_str_list(args.test_attack_types) or [args.attack_type], magnitudes,
                parse_int_list(args.attacked_counts), parse_int_list(args.test_seed_offsets),
                parse_str_list(args.test_attack_policies)):
            test_seed = args.seed + offset + 10000 + window * 100 + int(mag * 1000) + k + seed_offset
            original = inject_fdi(raw[te], mag, k, args.attack_fraction, args.episode_len,
                                  scale, typ, test_seed, ctx)
            attack = original if policy == 'original' else enforce_nonnegative(raw[te], original)
            test = dataset(te, attack, args.max_test_windows)
            sc = score(test)
            ix = test.starts + ctx
            xt = features(sc, ts[te][ix], test)
            audit, zero, negative, attacked = attack_audit(raw[te], attack, original, ix)
            m = {**meta, **audit, 'r_attack_policy':policy, 'r_seed_offset':seed_offset,
                 'r_test_seed':test_seed,
                 'r_attack_plan_sha256':array_digest(ix, original.event_labels, original.variable_labels,
                                                    original.episode_id, original.episode_position),
                 **build_attack_structure_diagnostic(
                meter_id=meter.meter_id, window_size=window, lambda_reg=lam,
                magnitude=mag, n_attacked=k, attack_type=typ, attacked=attack,
                intended_episode_len=args.episode_len, required_clean_gap=ctx,
            ), "scenario_sha256": array_digest(ix, attack.data, attack.event_labels,
                                                 attack.variable_labels, ts[te][ix].asi8),
                "n_test_predictions": len(ix), "n_positive_targets": int(sc.y_event.sum()),
                **split_rank_statistics(sc),
                "labeled_attacked_channel_no_change_fraction": mean_or_nan(
                    (attack.data[ix] == raw[te][ix])[sc.y_var.astype(bool)])}
            if not m["all_episode_gaps_valid"]:
                raise RuntimeError("Episódios não respeitam o intervalo limpo.")
            post = immediate_post_mask(attack.event_labels, ts[te].asi8, ix)
            diag = {**interval_diagnostics(sc.quantiles, sc.targets, sc.y_var, qref),
                    **five_diagnostics(sc.quantiles_full, sc.targets, sc.y_var, fref)}
            m.update({f"test_{n}_{f}": float(a[j]) for n, a in diag.items() for j, f in enumerate(FEATURES)})
            for name, candidate in methods.items():
                det, loc, per_var = evaluate_candidate(name, candidate, xt, sc, m, post,
                                                       attack.episode_position[ix], budgets[name], args, (zero, negative, attacked))
                outputs[0].append(det)
                outputs[1].append(loc)
                outputs[2].extend(per_var)
        profile(args,timer,model,dataset(te,limit=args.max_test_windows),datasets[0],methods,empirical,qref,fref,scaler,floor,scale,meta,args.cost_rows,legacy=legacy)
        timer.finish_config(start, first)
        print(f"  N={window} | lambda={lam:g} | pesos={weight} | históricos={rate:.0%} | "
              f"configuração concluída em {format_duration(timing[-1]['elapsed_seconds'])}", flush=True)
    return outputs


# =============================================================================
# 5. Auditoria e exportação — cinco CSVs e resumo no terminal
# =============================================================================


def export(args, outputs, timing, start):
    det, loc, per_var = map(pd.DataFrame, outputs[:3])
    frames = (det, loc, per_var)
    expected_scenarios = (len(args.cohort_ids) * len(parse_int_list(args.train_seed_offsets)) * len(parse_int_list(args.window_sizes)) *
        len(predictor_conditions()) *
        len(parse_str_list(args.test_attack_types) or [args.attack_type]) *
        len(parse_float_list(args.magnitudes)) * len(parse_int_list(args.attacked_counts)) *
        len(parse_int_list(args.test_seed_offsets)) * len(parse_str_list(args.test_attack_policies)))
    for frame in frames:
        if set(frame.meter_id) != set(args.cohort_ids) or len(frame[KEYS].drop_duplicates()) != expected_scenarios:
            raise RuntimeError('Cobertura da coorte independente incompleta.')
        if set(frame.s_cohort_sha256) != {args.cohort_metadata['s_cohort_sha256']}:
            raise RuntimeError('Identidade da coorte inconsistente.')
    canonical = None
    for frame, extra in zip(frames, (["method"], ["localization_method"], ["localization_method", "feature"])):
        if frame.empty or frame.duplicated(KEYS + extra).any():
            raise RuntimeError("Resultados vazios ou duplicados.")
        method_field = extra[0]
        for (lam,rate), part in frame.groupby(["lambda_reg","history_corruption_rate"]):
            expected = set(methods_for(lam,rate))
            if not part.groupby(KEYS)[method_field].agg(set).map(lambda x: x == expected).all():
                raise RuntimeError("Métodos da X incompletos.")
            if not (part.groupby(KEYS).size() == len(expected)*(3 if frame is per_var else 1)).all():
                raise RuntimeError("Cobertura de candidatos incompleta.")
        ref = frame[KEYS + HASHES].drop_duplicates().sort_values(KEYS).reset_index(drop=True)
        if canonical is None:
            canonical = ref
        else:
            pd.testing.assert_frame_equal(canonical, ref)
        if len(ref) != len(frame[KEYS].drop_duplicates()):
            raise RuntimeError("Candidatos não usam os mesmos cenários.")
    for frame, method, fields in (
        (det, "method", ["threshold", "effective_method", "validation_f1", "validation_macro_f1"]),
        (loc, "localization_method", ["event_threshold", "effective_method"]),
        (per_var, "localization_method", ["variable_threshold", "variable_validation_f1"]),
    ):
        group = CONFIG_KEYS + [method] + (["feature"] if frame is per_var else [])
        if not (frame.groupby(group)[fields].nunique(dropna=False) == 1).all().all():
            raise RuntimeError("Limiar ou seleção mudou entre cenários de teste.")
    # Pareamento dos hashes quando o usuário solicita mais de uma configuração.
    across = [k for k in KEYS if k not in ("lambda_reg", "weight_config", "history_corruption_rate")]
    for field in [h for h in HASHES if h != "history_corruption_mask_sha256"]:
        if not (det.groupby(across)[field].nunique() == 1).all():
            raise RuntimeError(f"Ablação não pareada: {field}")
    # Entre sementes de ajuste, somente os pesos iniciais podem variar.
    across_seeds = [k for k in KEYS if k != "t_train_seed_offset"]
    for field in [h for h in HASHES if h != "initial_weights_sha256"] + ["r_attack_plan_sha256", "r_test_seed", "history_corruption_seed"]:
        if not (det.groupby(across_seeds)[field].nunique(dropna=False) == 1).all():
            raise RuntimeError(f"Dados não pareados entre sementes de ajuste: {field}")
    expected_offsets = set(parse_int_list(args.train_seed_offsets))
    if not det.groupby(across_seeds + ["method"])["t_train_seed_offset"].agg(set).map(lambda x: x == expected_offsets).all():
        raise RuntimeError("Cobertura de sementes de ajuste incompleta.")
    if not (det.groupby(across_seeds)["initial_weights_sha256"].nunique() == len(expected_offsets)).all():
        raise RuntimeError("Pesos iniciais não variaram entre sementes de ajuste.")
    # Para a ablação de lambda, inclusive a máscara de históricos deve ser idêntica.
    paired_lambda = [k for k in KEYS if k != "lambda_reg"]
    if not (det.groupby(paired_lambda)["history_corruption_mask_sha256"].nunique() == 1).all():
        raise RuntimeError("Máscaras de perturbação não pareadas entre lambdas.")
    # A X utiliza apenas a configuração final do Transformer.
    q3 = det[det.method == Q_METHODS[2]]
    condition_keys = [k for k in KEYS if k not in ('lambda_reg','history_corruption_rate')]
    if not q3.groupby(condition_keys)['u_predictor_condition'].agg(set).map(
            lambda x: x == {'reference'}).all():
        raise RuntimeError('Condições de ablação do preditor incompletas.')
    merged = det.merge(loc, left_on=KEYS + ["method"],
                       right_on=KEYS + ["localization_method"], suffixes=("_det", "_loc"))
    np.testing.assert_allclose(merged.recall, merged.event_detection_coverage, equal_nan=True)
    # N1 e O2 têm exatamente a mesma decisão de evento de G1, inclusive no teste.
    reference = det[det.method == G_METHODS[0]].sort_values(KEYS).reset_index(drop=True)
    fields = ['threshold', 'validation_f1', 'validation_fpr', 'recall', 'f1',
              'precision', 'false_positive_rate', 'post_attack_false_positive_rate']
    for name in FIXED_DETECTOR_METHODS:
        if name not in METHOD_NAMES:
            continue
        trial = det[det.method == name].sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(reference[KEYS+fields], trial[KEYS+fields])
    # Verifica o pareamento de episódios e amplitudes entre políticas de teste.
    pair_keys = [k for k in KEYS if k != 'r_attack_policy']
    if not (det.groupby(pair_keys)['r_attack_plan_sha256'].nunique() == 1).all():
        raise RuntimeError('Planos de ataque não pareados entre políticas.')
    restricted = det[det.r_attack_policy == 'nonnegative']
    if (restricted.r_n_negative_attacked != 0).any():
        raise RuntimeError('Medições adulteradas negativas no cenário restrito.')
    if not (det.groupby(pair_keys)['r_attack_policy'].agg(set).map(
            lambda x: x == set(parse_str_list(args.test_attack_policies)))).all():
        raise RuntimeError('Políticas incompletas.')
    output = Path(args.output_dir)
    for name, frame in zip(("metrics_by_scenario.csv", "metrics_localizacao.csv",
                            "metrics_localizacao_por_variavel.csv"), frames):
        frame.to_csv(output / name, index=False)
    total = sum(r["elapsed_seconds"] for r in timing if r["row_type"] == "fit")
    timing.extend([
        dict(row_type="summary", stage="run", method="sum_of_measured_fits", elapsed_seconds=total),
        dict(row_type="summary", stage="run", method="end_to_end_before_timing_export", elapsed_seconds=perf_counter() - start),
    ])
    cost = pd.DataFrame(args.cost_rows)
    inv = cost[cost.stage == 'inventory']
    expected_inventory = len(args.cohort_ids) * 3
    if len(inv) != expected_inventory or inv.duplicated(['meter_id','lambda_reg','method']).any():
        raise RuntimeError('Inventário computacional incompleto ou duplicado.')
    latency = cost[cost.stage != 'inventory']
    if not np.isfinite(latency.w_latency_p50_ms).all() or (latency.w_latency_p50_ms <= 0).any():
        raise RuntimeError('Latências inválidas.')
    for (mid, lam, method), _ in inv.groupby(['meter_id','lambda_reg','method']):
        sub = latency[(latency.meter_id == mid) & (latency.lambda_reg == lam) & (latency.method == method)]
        if set(sub.stage) != {'feature_extraction','classifier_decision','end_to_end_prepared_windows','legacy_classifier_decision','legacy_end_to_end_prepared_windows'}:
            raise RuntimeError('Perfil por método incompleto.')
    cost.to_csv(output / "computational_cost.csv", index=False)
    export_timing(timing, output / "training_times.csv")
    print_summary(det, loc, per_var, cost, quick=args.quick,
                  timing={"Tempo acumulado dos ajustes": format_duration(total),
                          "Tempo até a exportação dos resultados": format_duration(perf_counter() - start)},
                  output_dir=output)


# =============================================================================
# 6. Interface de linha de comando
# =============================================================================


def main(args):
    if args.mode=="infer":
        return infer_csv(args)
    if args.interactive:
        configure_interactive(args)
    validate_test_selection(args)
    start = perf_counter()
    checks = [
        (parse_float_list(args.history_corruption_rates), lambda x: 0 <= x <= 1),
        (parse_float_list(args.lambda_regs), lambda x: np.isfinite(x) and x >= 0),
        (parse_float_list(args.magnitudes), lambda x: np.isfinite(x) and 0 < x <= MAX_TEST_MAGNITUDE),
        (parse_int_list(args.attacked_counts), lambda x: 1 <= x <= 3),
        (parse_int_list(args.window_sizes), lambda x: x >= 3),
    ]
    for values, check in checks:
        if not values or len(values) != len(set(values)) or not all(map(check, values)):
            raise ValueError("Lista de parâmetros inválida.")
    parse_weight_configs(args.weight_configs)
    train_offsets = validate_training_offsets(parse_int_list(args.train_seed_offsets))
    seeds = parse_int_list(args.test_seed_offsets)
    policies = parse_str_list(args.test_attack_policies)
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError('Offsets de sementes devem ser únicos e não negativos.')
    if not policies or len(set(policies)) != len(policies) or not set(policies) <= set(POLICIES):
        raise ValueError('Políticas de teste inválidas.')
    types = parse_str_list(args.test_attack_types) or [args.attack_type]
    if len(set(types)) != len(types) or not all(t in ("relative", "scale", "bias", "coordinated") for t in types):
        raise ValueError("Tipos de ataque inválidos ou repetidos.")
    if (args.n_meters < 0 or args.d_model < 2 or args.n_heads < 1 or
        args.d_model % args.n_heads or args.e_layers < 1 or not 0 <= args.dropout < 1 or
        not np.isfinite(args.lr) or args.lr <= 0):
        raise ValueError("Parâmetros de arquitetura inválidos.")
    if not 0 < args.attack_fraction < 1 or min(args.episode_len, args.epochs, args.patience,
                                                 args.batch_size, args.classifier_mlp_iterations) < 1:
        raise ValueError("Parâmetros de treinamento inválidos.")
    if not args.quick:
        # Treinamento congelado; apenas quantidade de medidores e cenários de teste
        # podem variar, além de caminhos e dispositivo.
        defaults = parser().parse_args([])
        frozen = ('window_sizes','lambda_regs','weight_configs','history_corruption_rates',
                  'test_attack_types','test_seed_offsets',
                  'test_attack_policies','d_model','n_heads','e_layers','epochs','batch_size',
                  'patience','episode_len','seed','classifier_mlp_iterations','dropout','lr',
                  'attack_fraction','rank_threshold','max_train_windows','max_val_windows',
                  'max_test_windows','attack_type','train_seed_offsets')
        parsers = dict(window_sizes=parse_int_list,lambda_regs=parse_float_list,
                       weight_configs=parse_weight_configs,history_corruption_rates=parse_float_list,
                       magnitudes=parse_float_list,attacked_counts=parse_int_list,
                       test_attack_types=parse_str_list,test_seed_offsets=parse_int_list,
                       test_attack_policies=parse_str_list,train_seed_offsets=parse_int_list)
        changed = [k for k in frozen if parsers.get(k, lambda x:x)(getattr(args,k)) !=
                   parsers.get(k, lambda x:x)(getattr(defaults,k))]
        if changed:
            raise ValueError('Protocolo da T congelado; parâmetros alterados: ' + ', '.join(changed))
    if (parse_float_list(args.lambda_regs) != [0.025] or parse_float_list(args.history_corruption_rates) != [0.30] or parse_weight_configs(args.weight_configs) != ["equal"]):
        raise ValueError("A X preserva a configuração final do preditor.")
    if args.quick:
        # Teste de funcionamento; não comparar seus resultados com o experimento real.
        args.epochs = 1
        args.d_model = min(args.d_model, 32)
        args.window_sizes = "8"
        args.max_train_windows, args.max_val_windows, args.max_test_windows = 1500, 500, 800
        args.classifier_mlp_iterations = min(args.classifier_mlp_iterations, 3)
    cohort = select_cohort(Path(args.data_dir), Path(args.approved_meters_file), args.n_meters,
                           parse_str_list(args.meter_ids), parse_str_list(args.extra_excluded_meter_ids),
                           available_only=True)
    if not args.quick:
        # Preserva o prefixo histórico; a expansão usa a mesma ordenação SHA-256.
        prefix = min(args.n_meters, len(S_COHORT))
        if tuple(cohort.selected[:prefix]) != S_COHORT[:prefix]:
            print("Aviso: seleção diferente da coorte histórica; avaliação personalizada, não reprodução do artigo.", flush=True)
        elif args.n_meters >= len(S_COHORT):
            validate_cohort(cohort.selected[:len(S_COHORT)])
    full = is_full_evaluation(args, cohort.selected)
    protocol = "quick_smoke" if args.quick else ("frozen_q3_optimized" if full else "custom_test_q3_optimized")
    paths = cohort.paths
    args.cohort_ids = cohort.selected
    args.cohort_metadata = {**cohort.metadata(), "s_protocol": "quick_smoke" if args.quick else ("frozen_v68r" if full else "custom_test"),
                            "t_protocol": "quick_smoke" if args.quick else ("frozen_v68s_training_seeds" if full else "custom_test"),
                            "u_protocol": protocol,
                            "x_training_magnitudes": TRAIN_MAGNITUDES,
                            "x_test_magnitudes": args.magnitudes,
                            "x_test_attacked_counts": args.attacked_counts,
                            "t_train_seed_offsets": args.train_seed_offsets}
    print(f"  Protocolo: {protocol} | magnitudes de teste: {args.magnitudes} | k: {args.attacked_counts}", flush=True)
    print(f"  Magnitudes fixas de treinamento/calibração: {TRAIN_MAGNITUDES}", flush=True)
    # O manifesto completo de IDs é preservado no CSV de tempos, mesmo em coortes grandes.
    preview = ", ".join(cohort.selected[:20])
    if len(cohort.selected) > 20:
        preview += f" ... (+{len(cohort.selected)-20}; lista completa em training_times.csv)"
    print("  Medidores selecionados antes do treinamento: " + preview, flush=True)
    print(f"  Aprovados={len(cohort.approved)} | elegíveis={len(cohort.eligible)} | "
          f"disponíveis localmente={len(cohort.available)} | excluídos conhecidos={len(set(cohort.approved) & set(cohort.excluded))} | seleção={cohort.mode}", flush=True)
    print("  Referência: treinamento e avaliação de 20 SMs com 4 magnitudes levaram aproximadamente 1 h "
          "(52 min : 53 seg, GPU RTX 3070 Laptop). Quanto mais SMs, maior o tempo; "
          "o tempo também depende do hardware e dos cenários.", flush=True)
    if len(cohort.selected) > 20:
        print("  Avaliação ampliada: não corresponde à coorte do artigo; "
              "verifique o espaço em disco e a RAM disponíveis.", flush=True)
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Pasta de saída não vazia.")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    total_configs = (len(paths) * len(train_offsets) * len(parse_int_list(args.window_sizes))
                     * len(predictor_conditions()))
    print(f"=== ALoRa-FDI V6.8X | medidores={len(paths)} | "
          f"Transformers={total_configs} | device={device} ===", flush=True)
    args.cost_rows = []
    outputs, timing = tuple([] for _ in range(3)), []
    timing.append(dict(**args.cohort_metadata, row_type="summary", stage="selection", method="cohort_manifest",
                       elapsed_seconds=0., s_selected_ids=",".join(cohort.selected),
                       s_excluded_ids=",".join(cohort.excluded)))
    with tempfile.TemporaryDirectory(prefix="alora_v68x_") as temp:
        for i, path in enumerate(paths, 1):
            ms, first = perf_counter(), len(timing)
            meter = load_meter(path, 8000 if args.quick else None)
            print(f"[{i}/{len(paths)}] Iniciando {meter.meter_id} | concluídos: {i-1}/{len(paths)}", flush=True)
            for j, train_offset in enumerate(train_offsets, 1):
                print(f"  Semente de ajuste {j}/{len(train_offsets)} | offset={train_offset}", flush=True)
                for window in parse_int_list(args.window_sizes):
                    for dst, src in zip(outputs, run_meter(args, meter, window, device, temp, timing, train_offset)):
                        dst.extend(src)
            elapsed = perf_counter() - ms
            fits = sum(r["elapsed_seconds"] for r in timing[first:] if r["row_type"] == "fit")
            past = sum(r["elapsed_seconds"] for r in timing if r["stage"] == "meter" and r["method"] == "end_to_end")
            eta = (past + elapsed) / i * (len(paths) - i)
            timing.extend([
                dict(row_type="summary", stage="meter", method="sum_of_measured_fits", meter_id=meter.meter_id, elapsed_seconds=fits),
                dict(row_type="summary", stage="meter", method="end_to_end", meter_id=meter.meter_id,
                     elapsed_seconds=elapsed, meters_completed=i, meters_total=len(paths), estimated_remaining_seconds=eta),
            ])
            print(f"[{i}/{len(paths)}] {meter.meter_id} concluído | {i/len(paths):.1%} | "
                  f"ajustes={format_duration(fits)} | medidor={format_duration(elapsed)} | "
                  f"restante estimado={format_duration(eta)}", flush=True)
    if args.mode=="train":
        export_timing(timing,Path(args.output_dir)/"training_times.csv")
        print(f"Treinamento concluído: {len(paths)} medidores | modelos em {out.resolve() / 'models'} | total={format_duration(perf_counter() - start)}", flush=True)
    else:
        export(args, outputs, timing, start)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    strings = dict(data_dir="./smart_measurement", approved_meters_file="smart_meters_aprovados.txt",
                   meter_ids="", extra_excluded_meter_ids="", window_sizes="16", lambda_regs="0.025", weight_configs="equal",
                   history_corruption_rates="0.30", magnitudes=DEFAULT_TEST_MAGNITUDES,
                   attacked_counts="1,2,3", test_attack_types="", test_seed_offsets="0,1000000,2000000",
                   test_attack_policies="original,nonnegative", train_seed_offsets="0", output_dir="resultados_alora_fdi_v68x", device=None)
    integers = dict(n_meters=20, d_model=128, n_heads=4, e_layers=3, epochs=20,
                    batch_size=256, patience=3, episode_len=4, seed=62, classifier_mlp_iterations=100)
    floats = dict(dropout=0., lr=1e-4, attack_fraction=.10, rank_threshold=.01)
    for name, value in strings.items():
        p.add_argument("--" + name, default=value)
    for name, value in integers.items():
        p.add_argument("--" + name, type=int, default=value)
    for name, value in floats.items():
        p.add_argument("--" + name, type=float, default=value)
    for name in ("max_train_windows", "max_val_windows", "max_test_windows"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--attack_type", choices=["relative", "scale", "bias", "coordinated"], default="relative")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--interactive", action="store_true", help="Escolher medidores, magnitudes em %% e cardinalidades antes da avaliação.")
    p.add_argument("--mode", choices=["evaluate","train","infer"], default="evaluate")
    p.add_argument("--model_file")
    p.add_argument("--input_csv")
    p.add_argument("--trust_model_file", action="store_true")
    p.add_argument("--inference_method", choices=["Q3","P1"],default="Q3")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
