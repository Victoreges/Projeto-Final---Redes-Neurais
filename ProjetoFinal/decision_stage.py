"""Candidatos e seleção da V6.8F, exclusivamente na calibração cronológica."""

from dataclasses import dataclass, field
from typing import Callable
from itertools import product

import numpy as np

from alora_core import choose_threshold_from_validation
from classifiers import (
    MASKS, METHODS, SET_MODELS, SET_METHODS, BALANCED_SPECS, Y_METHODS,
    fit_fusion, shared_thresholds, fit_set_model, fit_balanced_set_model,
    decode, calibration_stats, fit_rejection, selection_key,
)
from improvements import fit_experiments
from individual_models import (
    fit_individual_thresholds, fit_joint, fit_multitask, fit_specialists,
    joint_outputs,
)
from pipeline import classification_counts


# Ajuste e seleção originais da V6.8E (sem alteração da lógica).
def fit_second_stage(args, timer, xf, xc, yf, yc, seed):
    detectors, thresholds, val_f1s, cal_values = {}, {}, {}, {}
    for name, mode, family in [(n, 'base', n) for n in METHODS]+[(f'b_{m}_{k}_event',
        m, f'supervised_{k}_full') for m in ('signed', 'temporal', 'q5') for k in ('logistic',
        'mlp')]:
        model = timer.measure('event_detector', name, fit_fusion, xf[mode],
            yf, family, seed, args.classifier_mlp_iterations, full_feature_count=xf[mode].shape[1])
        detectors[name] = (mode, model)
        cal_values[name] = model.predict(xc[mode]).max(axis=1)
        thresholds[name], val_f1s[name] = choose_threshold_from_validation(cal_values[name], yc.any(axis=1))
    v = max(METHODS, key=val_f1s.get)
    event = max([v, *[n for n in detectors if n not in METHODS]], key=val_f1s.get)
    gate = cal_values[v]>thresholds[v]
    localizers, stats = {}, {}
    def register(name, mode, model, rejection=False):
        p = model.predict(xc[mode])
        c, _ = decode(p)
        suffix = '_argmax' if rejection else ''
        localizers[name+suffix] = (mode, model, 0.)
        stats[name+suffix] = calibration_stats(c, yc, gate, args.x_rejection_penalty)
        if rejection:
            th, st = fit_rejection(p, yc, gate, args.x_rejection_penalty)
            localizers[name+'_reject'] = (mode, model, th)
            stats[name+'_reject'] = st
    for name, kind in zip(SET_MODELS, ('logistic', 'mlp')):
        register(name, 'base', timer.measure('localizer_X', name, fit_set_model, xf['base'], yf, kind, seed, args.x_mlp_iterations),
            True)
    for name, kind, policy in BALANCED_SPECS:
        register(name, 'base', timer.measure('localizer_Y', name, fit_balanced_set_model, xf['base'], yf, kind, policy, seed, args.x_mlp_iterations),
            True)
    y = max((*SET_METHODS, *Y_METHODS), key=lambda n:selection_key(stats[n]))
    extended = []
    for mode in ('signed', 'temporal', 'q5'):
        for kind, policy in product(('logistic', 'mlp'), ('weighted', 'oversampled')):
            name = f'b_{mode}_{kind}_{policy}_set'
            extended.append(name)
            register(name, mode, timer.measure('localizer_extended', name, fit_balanced_set_model, xf[mode], yf, kind, policy, seed, args.x_mlp_iterations, full_feature_count=xf[mode].shape[1]))
    selective = max([y, *extended], key=lambda n:selection_key(stats[n]))
    compromise = max([y, *extended], key=lambda n:selection_key(stats[n], True))
    return detectors, thresholds, val_f1s, cal_values, localizers, stats, v, event, y, selective, compromise


@dataclass
class Candidate:
    """Uma política operacional com detector e identificação individual."""

    name: str
    experiment: str
    mode: str
    inference: Callable
    decision: str = "individual"
    source_model: str = ""
    threshold: float = np.nan
    validation_f1: float = np.nan
    variable_thresholds: np.ndarray | None = None
    variable_validation_f1: np.ndarray | None = None
    validation_macro_f1: float = np.nan
    validation_fpr: float = np.nan
    metadata: dict = field(default_factory=dict)

    def scores(self, blocks):
        event, variables, hard = self.inference(blocks if self.mode == "multiple" else blocks[self.mode])
        if event.shape != (len(variables),) or variables.shape != (len(event), 3):
            raise RuntimeError("Dimensões de saída inválidas.")
        if not np.isfinite(event).all() or not np.isfinite(variables).all():
            raise RuntimeError("Scores inválidos.")
        return event, variables, hard

    def predict(self, blocks):
        event, variables, hard = self.scores(blocks)
        alarm = event > self.threshold
        if self.decision == "argmax":
            pred = hard
        else:
            pred = variables >= self.variable_thresholds
        return event, variables, alarm, pred

    def calibrate(self, blocks, labels):
        event, variables, hard = self.scores(blocks)
        truth = labels.any(axis=1)
        self.threshold, self.validation_f1 = choose_threshold_from_validation(event, truth)
        gate = event > self.threshold
        self.validation_fpr = float(gate[~truth].mean())
        if self.decision == "argmax":
            self.variable_thresholds = np.full(3, np.nan)
            pred = hard
        elif self.decision == "shared":
            self.variable_thresholds = shared_thresholds(self.threshold)
            pred = variables >= self.variable_thresholds
        else:
            self.variable_thresholds, _ = fit_individual_thresholds(variables, labels, gate)
            pred = variables >= self.variable_thresholds
        self.variable_validation_f1 = np.array([
            classification_counts(labels[:, j], pred[:, j] & gate)["f1"]
            for j in range(3)
        ])
        self.validation_macro_f1 = float(self.variable_validation_f1.mean())
        return self


def variable_outputs(model, x):
    p = model.predict(x)
    return p.max(axis=1), p, None


def multitask_outputs(model, x, explicit):
    event, p = model.predict(x)
    return (event if explicit else p.max(axis=1)), p, None


def fit_candidates(args, timer, fit, cal, fit_labels, cal_labels, seed, magnitudes):
    """Todos os candidatos usam o mesmo preditor e as mesmas amostras.

    A referência D e os controles E utilizam o ajuste original da E.
    As duas políticas F1 usam o mesmo modelo conjunto por família;
    F1_E4_individual reutiliza o modelo E4 ponderado.
    Nenhum candidato é treinado ou selecionado no bloco de teste.
    """
    if not cal_labels.any() or cal_labels.any(1).all():
        raise ValueError("Calibração precisa conter eventos normais e atacados.")

    candidates = {}

    def register(candidate):
        candidates[candidate.name] = candidate.calibrate(cal, cal_labels)

    # Reutiliza o ajuste original da E, sem reimplementar seus seletores.
    (detectors, thresholds, val_f1s, _, localizers, _, v, event,
     _, _, compromise) = fit_second_stage(args, timer, fit, cal, fit_labels, cal_labels, seed)
    mode, model = detectors[event]
    winner = Candidate(event, "F0", mode,
                       lambda x, m=model: variable_outputs(m, x), "shared")
    register(Candidate("validation_selected_b_event", "F0", mode,
                       winner.inference, "shared", event))
    register(Candidate("F0_individual", "F0", mode, winner.inference, source_model=event))
    # Controle original E0–E4, com as colunas, família, pesos e rejeição da E.
    experiments, details = fit_experiments(
        args, timer, fit, cal, fit_labels, cal_labels, magnitudes, seed,
        detectors, localizers, v, compromise,
    )

    def original_outputs(experiment, blocks):
        score, marginal, classes = experiment.infer(blocks)
        return score, marginal, MASKS[classes]

    for name, experiment in experiments.items():
        metadata = {**details[name],
                    "e_detector_mode": experiment.detector_mode,
                    "e_detector_family": "mlp" if detectors[v][1].mlp else "logistic",
                    "e_detector_columns": ",".join(map(str, experiment.detector_columns)),
                    "e_localizer_mode": experiment.localizer_mode,
                    "e_original_rejection": experiment.rejection,
                    "e_joint": experiment.joint}
        inference = lambda blocks, m=experiment: original_outputs(m, blocks)
        register(Candidate(name, name, "multiple", inference, "argmax", name,
                           metadata=metadata))
        if name == "E4":
            # A única diferença é a decisão de localização, sem novo ajuste.
            register(Candidate("F1_E4_individual", "F1", "multiple", inference,
                               "individual", "E4", metadata=metadata.copy()))

    # Controle pareado: mesmas entradas novas, MLP multirrótulo já conhecido.
    model = timer.measure(
        "F0_detector", "F0_relative", fit_fusion, fit["relative"], fit_labels,
        "supervised_mlp_full", seed, args.classifier_mlp_iterations,
        full_feature_count=fit["relative"].shape[1],
    )
    register(Candidate("F0_relative", "F0", "relative",
                       lambda x, m=model: variable_outputs(m, x)))

    # F1: ablação da decisão (argmax vs marginais) no mesmo classificador.
    for kind in ("logistic", "mlp"):
        model = timer.measure("F1_joint", kind, fit_joint, fit["relative"],
                              fit_labels, kind, seed, args.classifier_mlp_iterations)
        for policy in ("argmax", "individual"):
            register(Candidate(f"F1_{kind}_{policy}", "F1", "relative",
                               lambda x, m=model: joint_outputs(m.predict(x)), policy,
                               source_model=f"F1_{kind}_joint"))

    # F2: especialistas locais; contexto dos demais canais como ablação.
    for kind in ("logistic", "mlp"):
        for context in (False, True):
            suffix = "context" if context else "local"
            name = f"F2_{kind}_{suffix}"
            model = timer.measure("F2_specialists", name, fit_specialists,
                                  fit["relative"], fit_labels, kind, context, seed,
                                  args.classifier_mlp_iterations)
            register(Candidate(name, "F2", "relative",
                               lambda x, m=model: variable_outputs(m, x)))

    # F3: cabeça de evento explícita, comparada ao max das cabeças individuais.
    model = timer.measure("F3_multitask", "F3", fit_multitask,
                          fit["relative"], fit_labels, seed,
                          args.classifier_mlp_iterations, args.multitask_alpha)
    for explicit in (True, False):
        name = "F3_event" if explicit else "F3_max"
        register(Candidate(name, "F3", "relative",
                           lambda x, m=model, e=explicit: multitask_outputs(m, x, e),
                           source_model="F3_multitask"))

    # Seletores congelados antes da avaliação. Empates: maior macro-F1 (ou
    # F1 do evento), depois menor FPR. Nenhuma combinação F4 a priori.
    def event_key(c):
        return c.validation_f1, c.validation_macro_f1, -c.validation_fpr

    def variable_key(c):
        return c.validation_macro_f1, c.validation_f1, -c.validation_fpr

    detection = max(candidates.values(), key=event_key)
    individual = max(candidates.values(), key=variable_key)
    return candidates, {
        "validation_selected_b_event": event,
        "f_validation_selected_detection": detection.name,
        "f_validation_selected_individual": individual.name,
    }


# =============================================================================
# V6.8J — somente os três membros fixos do ensemble G1
# =============================================================================


def fit_g1_members(args, timer, fit, cal, fit_labels, cal_labels, seed):
    """Reproduz os ajustes F1/F2 da I sem treinar candidatos descartados.

    Cada MLP recebe explicitamente a mesma semente, atributos e parâmetros
    da I. Nenhum resultado de teste participa do ajuste ou da calibração.
    """
    candidates = {}
    joint = timer.measure("F1_joint", "mlp", fit_joint, fit["relative"],
                          fit_labels, "mlp", seed, args.classifier_mlp_iterations)
    candidate = Candidate("F1_mlp_individual", "F1", "relative",
                          lambda x, m=joint: joint_outputs(m.predict(x)),
                          source_model="F1_mlp_joint")
    candidates[candidate.name] = candidate.calibrate(cal, cal_labels)
    for context in (False, True):
        name = f"F2_mlp_{'context' if context else 'local'}"
        model = timer.measure("F2_specialists", name, fit_specialists,
                              fit["relative"], fit_labels, "mlp", context,
                              seed, args.classifier_mlp_iterations)
        candidate = Candidate(name, "F2", "relative",
                              lambda x, m=model: variable_outputs(m, x))
        candidates[name] = candidate.calibrate(cal, cal_labels)
    return candidates
