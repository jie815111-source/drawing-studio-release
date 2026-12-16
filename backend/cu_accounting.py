"""Independent CU (Compute Unit) accounting ledger split across Drawing, LLM and video upscaling runtimes."""
from __future__ import annotations

import json
import math
import os
import time
import uuid
from pathlib import Path

from .runtime import private_json

ROOT = Path(os.environ.get('DRAWING_ROOT', str(Path(__file__).resolve().parent.parent)))

VALID_SCOPES = ('image', 'llm', 'upscale')
SCOPE_LABELS = {
    'image': '生图',
    'llm': '大模型',
    'upscale': '视频超分',
}

# Nominal hourly Colab CU burn rates used as priors before a runtime is observed alone.
DEFAULT_GPU_CU_RATES = {
    'CPU': 0.08,
    'T4': 1.96,
    'L4': 4.82,
    'V100': 5.36,
    'A100': 11.77,
    'A100_80GB': 14.0,
    'H100': 14.5,
    'G4': 12.0,
}

MAX_HISTORY_ENTRIES = 30


def _finite(val, default=0.0) -> float | None:
    try:
        num = float(val)
        return num if math.isfinite(num) else (None if default is None else float(default))
    except (TypeError, ValueError):
        return None if default is None else float(default)


def _blank_scope_state() -> dict:
    return {
        'active_session': None,
        'total_cu_used': 0.0,
        'total_uptime_seconds': 0.0,
        'session_count': 0,
        'history': [],
    }


def _blank_ledger() -> dict:
    return {
        'version': 1,
        'learned_gpu_rates': dict(DEFAULT_GPU_CU_RATES),
        'accounts': {},
        'scopes': {scope: _blank_scope_state() for scope in VALID_SCOPES},
    }


class CuLedger:
    """Tracks and apportions Colab CU consumption independently for each runtime."""

    def __init__(self, path: Path | str | None = None):
        if path is None:
            data_dir = Path(os.environ.get('DRAWING_DATA', str(ROOT / 'data')))
            self.path = data_dir / 'cu_ledger.json'
        else:
            self.path = Path(path)
        self.data = self._load()

    def _load(self) -> dict:
        base = _blank_ledger()
        try:
            raw = json.loads(self.path.read_text(encoding='utf-8'))
            if not isinstance(raw, dict):
                return base
        except (OSError, ValueError):
            return base

        learned = dict(DEFAULT_GPU_CU_RATES)
        if isinstance(raw.get('learned_gpu_rates'), dict):
            for k, v in raw['learned_gpu_rates'].items():
                rate = _finite(v, 0.0)
                if k and rate > 0:
                    learned[str(k).upper()] = rate
        base['learned_gpu_rates'] = learned

        if isinstance(raw.get('accounts'), dict):
            for aid, info in raw['accounts'].items():
                if isinstance(info, dict) and aid:
                    base['accounts'][str(aid)] = dict(info)

        raw_scopes = raw.get('scopes') or {}
        if isinstance(raw_scopes, dict):
            for scope in VALID_SCOPES:
                src = raw_scopes.get(scope)
                if not isinstance(src, dict):
                    continue
                target = _blank_scope_state()
                if isinstance(src.get('active_session'), dict):
                    target['active_session'] = dict(src['active_session'])
                target['total_cu_used'] = max(0.0, _finite(src.get('total_cu_used'), 0.0))
                target['total_uptime_seconds'] = max(0.0, _finite(src.get('total_uptime_seconds'), 0.0))
                try:
                    target['session_count'] = max(0, int(src.get('session_count') or 0))
                except (TypeError, ValueError):
                    target['session_count'] = 0
                hist = src.get('history')
                if isinstance(hist, list):
                    target['history'] = [dict(x) for x in hist[-MAX_HISTORY_ENTRIES:] if isinstance(x, dict)]
                base['scopes'][scope] = target
        return base

    def _persist(self):
        private_json(self.path, self.data)

    @staticmethod
    def _validate_scope(scope: str) -> str:
        s = str(scope or '').strip().lower()
        if s not in VALID_SCOPES:
            raise ValueError(f'Unsupported CU accounting scope: {scope}')
        return s

    def _scope_state(self, scope: str) -> dict:
        s = self._validate_scope(scope)
        scopes = self.data.setdefault('scopes', {})
        if s not in scopes or not isinstance(scopes[s], dict):
            scopes[s] = _blank_scope_state()
        return scopes[s]

    def _prior_rate(self, gpu: str | None) -> float:
        g = str(gpu or '').strip().upper()
        learned = self.data.get('learned_gpu_rates') or {}
        if g and g in learned and _finite(learned[g], 0.0) > 0:
            return float(learned[g])
        if g in DEFAULT_GPU_CU_RATES:
            return float(DEFAULT_GPU_CU_RATES[g])
        return 5.0

    def start_session(
        self,
        scope: str,
        *,
        account_id: str,
        gpu: str,
        model: str | None = None,
        endpoint: str | None = None,
        started_at: float | None = None,
        start_balance: float | None = None,
    ) -> dict:
        s = self._validate_scope(scope)
        st = self._scope_state(s)
        ts = float(started_at if started_at is not None else time.time())
        aid = str(account_id or 'default').strip() or 'default'
        gpu_u = str(gpu or '').strip().upper() or 'G4'
        existing = st.get('active_session')

        if isinstance(existing, dict):
            same_ep = bool(endpoint and existing.get('endpoint') == endpoint)
            same_pending = bool(
                not existing.get('endpoint')
                and existing.get('account_id') == aid
                and not endpoint
            )
            if same_ep or same_pending:
                existing['account_id'] = aid
                existing['gpu'] = gpu_u
                if model is not None:
                    existing['model'] = model
                if endpoint is not None:
                    existing['endpoint'] = endpoint
                self._persist()
                return dict(existing)
            self.end_session(s, reason='superseded', ended_at=ts)

        prior = self._prior_rate(gpu_u)
        sb_val = _finite(start_balance, None)
        session = {
            'session_id': uuid.uuid4().hex[:12],
            'scope': s,
            'account_id': aid,
            'gpu': gpu_u,
            'model': model,
            'endpoint': endpoint,
            'started_at': ts,
            'last_tick_ts': ts,
            'start_balance': sb_val,
            'session_cu_allocated': 0.0,
            'session_cu_estimated': 0.0,
            'measured_rate': None,
            'rate_hourly': round(prior, 3),
            'rate_source': 'prior',
        }
        st['active_session'] = session

        accounts = self.data.setdefault('accounts', {})
        other_active = any(
            sc != s
            and isinstance(self._scope_state(sc).get('active_session'), dict)
            and self._scope_state(sc)['active_session'].get('account_id') == aid
            and bool(self._scope_state(sc)['active_session'].get('endpoint'))
            for sc in VALID_SCOPES
        )
        if sb_val is not None:
            acct = accounts.get(aid)
            if not other_active or not isinstance(acct, dict) or acct.get('last_balance') is None:
                accounts[aid] = {
                    'last_balance': sb_val,
                    'last_ts': ts,
                    'consumption_rate': 0.0,
                    'assignments_count': None,
                }
        elif not other_active and aid in accounts:
            accounts[aid] = {
                'last_balance': None,
                'last_ts': ts,
                'consumption_rate': 0.0,
                'assignments_count': None,
            }
        self._persist()
        return dict(session)

    def bind_endpoint(
        self,
        scope: str,
        endpoint: str,
        *,
        gpu: str | None = None,
        model: str | None = None,
        account_id: str | None = None,
        start_balance: float | None = None,
        now: float | None = None,
    ) -> dict | None:
        s = self._validate_scope(scope)
        st = self._scope_state(s)
        act = st.get('active_session')
        ts = float(now if now is not None else time.time())
        if not isinstance(act, dict):
            return self.start_session(
                s,
                account_id=account_id or 'default',
                gpu=gpu or 'G4',
                model=model,
                endpoint=endpoint,
                start_balance=start_balance,
                started_at=ts,
            )
        was_unbound = not act.get('endpoint')
        act['endpoint'] = endpoint
        if was_unbound:
            act['started_at'] = ts
            act['last_tick_ts'] = ts
            if start_balance is not None and act.get('start_balance') is None:
                act['start_balance'] = _finite(start_balance, None)
        if gpu:
            act['gpu'] = str(gpu).strip().upper()
            if act.get('measured_rate') is None:
                act['rate_hourly'] = round(self._prior_rate(act['gpu']), 3)
        if model is not None:
            act['model'] = model
        if account_id:
            act['account_id'] = str(account_id).strip()
        self._persist()
        return dict(act)

    def end_session(
        self,
        scope: str,
        *,
        reason: str = 'stopped',
        ended_at: float | None = None,
    ) -> dict | None:
        s = self._validate_scope(scope)
        st = self._scope_state(s)
        act = st.get('active_session')
        if not isinstance(act, dict):
            return None

        ts = float(ended_at if ended_at is not None else time.time())
        started = _finite(act.get('started_at'), ts)
        last_tick = _finite(act.get('last_tick_ts'), started)
        if ts < started:
            ts = started
        dt = max(0.0, ts - last_tick)
        rate = _finite(act.get('measured_rate'), None)
        if rate is None or rate <= 0:
            rate = _finite(act.get('rate_hourly'), 0.0)
        if dt > 0 and rate > 0 and act.get('endpoint'):
            act['session_cu_estimated'] = max(0.0, _finite(act.get('session_cu_estimated'), 0.0)) + rate * (dt / 3600.0)

        allocated = max(0.0, _finite(act.get('session_cu_allocated'), 0.0))
        estimated = max(0.0, _finite(act.get('session_cu_estimated'), 0.0))
        final_cu = round(max(allocated, estimated), 3)
        uptime = max(0.0, ts - started) if act.get('endpoint') else 0.0

        is_empty_unbound = not act.get('endpoint') and final_cu == 0.0 and uptime == 0.0
        if not is_empty_unbound:
            st['total_cu_used'] = round(max(0.0, _finite(st.get('total_cu_used'), 0.0)) + final_cu, 3)
            st['total_uptime_seconds'] = round(max(0.0, _finite(st.get('total_uptime_seconds'), 0.0)) + uptime, 1)
            st['session_count'] = int(st.get('session_count') or 0) + 1

        record = {
            'session_id': act.get('session_id'),
            'scope': s,
            'account_id': act.get('account_id'),
            'gpu': act.get('gpu'),
            'model': act.get('model'),
            'endpoint': act.get('endpoint'),
            'started_at': started,
            'ended_at': ts,
            'uptime_seconds': round(uptime, 1),
            'cu_used': final_cu,
            'cu_actual': round(allocated, 3),
            'cu_estimated': round(estimated, 3),
            'rate_hourly': round(rate, 3),
            'reason': reason,
        }
        if not is_empty_unbound:
            hist = list(st.get('history') or [])
            hist.append(record)
            st['history'] = hist[-MAX_HISTORY_ENTRIES:]
        st['active_session'] = None
        self._persist()
        return record

    def _active_scopes_for_account(self, account_id: str, active_runtimes=None) -> list[dict]:
        aid = str(account_id or 'default').strip() or 'default'
        if active_runtimes is not None:
            hint_map = {}
            for item in active_runtimes:
                if not isinstance(item, dict):
                    continue
                sc = item.get('scope')
                if sc not in VALID_SCOPES:
                    continue
                item_aid = str(item.get('account_id') or 'default').strip() or 'default'
                if item_aid == aid and item.get('active', True):
                    hint_map[sc] = item
            # Ensure active_session entries exist for hinted scopes
            for sc, item in hint_map.items():
                if not item.get('endpoint'):
                    continue
                st = self._scope_state(sc)
                act = st.get('active_session')
                if not isinstance(act, dict) or act.get('account_id') != aid:
                    self.start_session(
                        sc,
                        account_id=aid,
                        gpu=item.get('gpu') or ('L4' if sc == 'llm' else 'G4'),
                        model=item.get('model'),
                        endpoint=item.get('endpoint'),
                    )
                elif item.get('endpoint') and not act.get('endpoint'):
                    act['endpoint'] = item['endpoint']
                    if item.get('gpu'):
                        act['gpu'] = str(item['gpu']).strip().upper()
                    if item.get('model') is not None:
                        act['model'] = item['model']

        sessions = []
        for sc in VALID_SCOPES:
            act = self._scope_state(sc).get('active_session')
            if isinstance(act, dict) and act.get('account_id') == aid and bool(act.get('endpoint')):
                if active_runtimes is not None:
                    # Only include if not explicitly inactive in active_runtimes
                    matched = next((x for x in active_runtimes if isinstance(x, dict) and x.get('scope') == sc), None)
                    if matched is not None and not matched.get('active', True):
                        continue
                sessions.append(act)
        return sessions

    def record_sample(
        self,
        account_id: str,
        balance: float | None,
        consumption_rate: float | None,
        assignments_count: int | None,
        active_runtimes=None,
        *,
        now: float | None = None,
    ):
        aid = str(account_id or 'default').strip() or 'default'
        ts = float(now if now is not None else time.time())
        bal = _finite(balance, None) if balance is not None else None
        rate_total = max(0.0, _finite(consumption_rate, 0.0)) if consumption_rate is not None else 0.0
        try:
            asg_count = int(assignments_count) if assignments_count is not None else None
        except (TypeError, ValueError):
            asg_count = None

        acct_sessions = self._active_scopes_for_account(aid, active_runtimes=active_runtimes)
        billable_sessions = [s for s in acct_sessions if s.get('endpoint') or (asg_count is None or asg_count > 0)]
        # Prefer sessions that already have an endpoint, or if none have endpoints yet while assignments_count > 0
        if any(s.get('endpoint') for s in acct_sessions):
            tracked = [s for s in acct_sessions if s.get('endpoint')]
        else:
            tracked = billable_sessions

        learned = self.data.setdefault('learned_gpu_rates', dict(DEFAULT_GPU_CU_RATES))

        # 1) Learn exact GPU burn rates when possible
        if len(tracked) == 1 and (asg_count is None or asg_count <= 1) and rate_total > 0:
            s0 = tracked[0]
            gpu0 = str(s0.get('gpu') or '').strip().upper()
            s0['measured_rate'] = round(rate_total, 4)
            s0['rate_source'] = 'measured'
            if gpu0:
                learned[gpu0] = round(rate_total, 4)
        elif len(tracked) == 2 and (asg_count is None or asg_count <= 2) and rate_total > 0:
            known = [s for s in tracked if _finite(s.get('measured_rate'), 0.0) > 0]
            unknown = [s for s in tracked if _finite(s.get('measured_rate'), 0.0) <= 0]
            if len(known) == 1 and len(unknown) == 1:
                k_rate = float(known[0]['measured_rate'])
                if rate_total > k_rate + 0.05:
                    inferred = round(max(0.1, rate_total - k_rate), 4)
                    unknown[0]['measured_rate'] = inferred
                    unknown[0]['rate_source'] = 'inferred'
                    u_gpu = str(unknown[0].get('gpu') or '').strip().upper()
                    if u_gpu:
                        learned[u_gpu] = inferred

        # 2) Compute weights & effective hourly rates per active tracked scope
        weights = {}
        sources = {}
        for s in tracked:
            sc = s['scope']
            m_rate = _finite(s.get('measured_rate'), 0.0)
            if m_rate > 0:
                weights[sc] = m_rate
                sources[sc] = s.get('rate_source') or 'measured'
            else:
                gpu_u = str(s.get('gpu') or '').strip().upper()
                if gpu_u and _finite(learned.get(gpu_u), 0.0) > 0:
                    weights[sc] = float(learned[gpu_u])
                    sources[sc] = 'learned' if gpu_u not in DEFAULT_GPU_CU_RATES or learned[gpu_u] != DEFAULT_GPU_CU_RATES[gpu_u] else 'prior'
                else:
                    weights[sc] = self._prior_rate(gpu_u)
                    sources[sc] = 'prior'

        effective_rates = {}
        if tracked:
            if asg_count == 0 and not any(s.get('endpoint') for s in tracked):
                for s in tracked:
                    effective_rates[s['scope']] = 0.0
            elif rate_total > 0 and (asg_count is None or asg_count <= len(tracked)):
                sum_w = sum(weights.values())
                if sum_w > 0:
                    for s in tracked:
                        sc = s['scope']
                        effective_rates[sc] = rate_total * (weights[sc] / sum_w)
                else:
                    even = rate_total / len(tracked)
                    for s in tracked:
                        effective_rates[s['scope']] = even
            else:
                for s in tracked:
                    sc = s['scope']
                    effective_rates[sc] = weights[sc]

        # 3) Integrate smooth estimated CU over elapsed dt since last tick
        for s in tracked:
            sc = s['scope']
            last_t = _finite(s.get('last_tick_ts'), _finite(s.get('started_at'), ts))
            dt = max(0.0, ts - last_t)
            r_i = effective_rates.get(sc, 0.0)
            if dt > 0 and r_i > 0:
                s['session_cu_estimated'] = max(0.0, _finite(s.get('session_cu_estimated'), 0.0)) + r_i * (dt / 3600.0)
            s['last_tick_ts'] = ts
            s['rate_hourly'] = round(r_i, 3)
            s['rate_source'] = sources.get(sc, s.get('rate_source') or 'prior')

        # 4) Reconcile real balance drop across active tracked scopes
        accounts = self.data.setdefault('accounts', {})
        prev_acct = accounts.get(aid) if isinstance(accounts.get(aid), dict) else {}
        prev_bal = _finite(prev_acct.get('last_balance'), None) if prev_acct.get('last_balance') is not None else None
        prev_ts = _finite(prev_acct.get('last_ts'), None) if prev_acct.get('last_ts') is not None else None

        if bal is not None and prev_bal is not None and prev_ts is not None and ts > prev_ts and tracked:
            acct_dt = ts - prev_ts
            dB = prev_bal - bal
            sum_r = sum(effective_rates.values())
            max_plausible = max(50.0, max(sum_r, rate_total) * (acct_dt / 3600.0) * 3.0 + 2.0)
            if 0.0 < dB <= max_plausible:
                external_exists = asg_count is not None and asg_count > len(tracked)
                if not external_exists:
                    if sum_r > 0:
                        for s in tracked:
                            share = dB * (effective_rates[s['scope']] / sum_r)
                            s['session_cu_allocated'] = max(0.0, _finite(s.get('session_cu_allocated'), 0.0)) + share
                    else:
                        share = dB / len(tracked)
                        for s in tracked:
                            s['session_cu_allocated'] = max(0.0, _finite(s.get('session_cu_allocated'), 0.0)) + share
                else:
                    # External notebook is active on the same account: bound tracked share by rate * dt
                    caps = {s['scope']: max(0.0, effective_rates[s['scope']] * (acct_dt / 3600.0)) for s in tracked}
                    cap_sum = sum(caps.values())
                    scale = min(1.0, dB / cap_sum) if cap_sum > 0 else 0.0
                    for s in tracked:
                        share = caps[s['scope']] * scale
                        s['session_cu_allocated'] = max(0.0, _finite(s.get('session_cu_allocated'), 0.0)) + share

        if bal is not None:
            accounts[aid] = {
                'last_balance': bal,
                'last_ts': ts,
                'consumption_rate': rate_total,
                'assignments_count': asg_count,
            }
        self._persist()

    def scope_metrics(self, scope: str, *, now: float | None = None) -> dict:
        s = self._validate_scope(scope)
        st = self._scope_state(s)
        ts = float(now if now is not None else time.time())
        act = st.get('active_session')
        completed_cu = max(0.0, _finite(st.get('total_cu_used'), 0.0))
        completed_uptime = max(0.0, _finite(st.get('total_uptime_seconds'), 0.0))
        session_count = int(st.get('session_count') or 0)

        if not isinstance(act, dict):
            return {
                'scope': s,
                'label': SCOPE_LABELS[s],
                'active': False,
                'endpoint': None,
                'account_id': None,
                'gpu': None,
                'model': None,
                'rate_hourly': 0.0,
                'rate_source': None,
                'session_cu_actual': None,
                'session_cu_allocated': None,
                'session_cu_estimated': None,
                'session_cu_used': None,
                'session_uptime_seconds': 0.0,
                'total_cu_used': round(completed_cu, 3),
                'completed_cu_used': round(completed_cu, 3),
                'total_uptime_seconds': round(completed_uptime, 1),
                'session_count': session_count,
                'shared_account': False,
                'history': list(st.get('history') or []),
            }

        aid = act.get('account_id')
        shared_account = any(
            (self._scope_state(other).get('active_session') or {}).get('account_id') == aid
            for other in VALID_SCOPES if other != s
        )

        started = _finite(act.get('started_at'), ts)
        last_tick = _finite(act.get('last_tick_ts'), started)
        rate = max(0.0, _finite(act.get('rate_hourly'), 0.0))
        dt = max(0.0, ts - last_tick)
        allocated = max(0.0, _finite(act.get('session_cu_allocated'), 0.0))
        estimated = max(0.0, _finite(act.get('session_cu_estimated'), 0.0))
        if dt > 0 and rate > 0 and act.get('endpoint'):
            estimated += rate * (dt / 3600.0)
        used = round(max(allocated, estimated), 3)
        uptime = max(0.0, ts - started) if act.get('endpoint') else 0.0

        return {
            'scope': s,
            'label': SCOPE_LABELS[s],
            'active': True,
            'endpoint': act.get('endpoint'),
            'account_id': aid,
            'gpu': act.get('gpu'),
            'model': act.get('model'),
            'rate_hourly': round(rate, 3),
            'rate_source': act.get('rate_source'),
            'session_cu_actual': round(allocated, 3),
            'session_cu_allocated': round(allocated, 3),
            'session_cu_estimated': round(estimated, 3),
            'session_cu_used': used,
            'session_uptime_seconds': round(uptime, 1),
            'total_cu_used': round(completed_cu + used, 3),
            'completed_cu_used': round(completed_cu, 3),
            'total_uptime_seconds': round(completed_uptime + uptime, 1),
            'session_count': session_count,
            'shared_account': shared_account,
            'history': list(st.get('history') or []),
        }

    def summary(self, *, now: float | None = None, account_id: str | None = None) -> dict:
        ts = float(now if now is not None else time.time())
        scopes = {sc: self.scope_metrics(sc, now=ts) for sc in VALID_SCOPES}
        accounts = self.data.get('accounts') or {}
        acct_snapshot = dict(accounts.get(account_id)) if account_id and isinstance(accounts.get(account_id), dict) else None
        return {
            'scopes': scopes,
            'learned_gpu_rates': dict(self.data.get('learned_gpu_rates') or {}),
            'accounts': {k: dict(v) for k, v in accounts.items() if isinstance(v, dict)},
            'active_account_snapshot': acct_snapshot,
            'combined_total_cu_used': round(sum(scopes[sc]['total_cu_used'] for sc in VALID_SCOPES), 3),
        }

    def reset_totals(self, scope: str | None = None) -> dict:
        targets = [self._validate_scope(scope)] if scope else list(VALID_SCOPES)
        for sc in targets:
            st = self._scope_state(sc)
            st['total_cu_used'] = 0.0
            st['total_uptime_seconds'] = 0.0
            st['session_count'] = 0
            st['history'] = []
        self._persist()
        return self.summary()
