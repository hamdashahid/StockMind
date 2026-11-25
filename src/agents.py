"""StockMind specialist agents, manager, Devil's Advocate and company memory."""
from dataclasses import dataclass, asdict
from collections import defaultdict
import numpy as np
import pandas as pd

FUNDAMENTAL = ["revenue_growth", "profit_margin", "debt_to_equity"]
TECHNICAL = ["momentum_20d", "sma_ratio", "rsi"]
SENTIMENT = ["sentiment_score"]
RISK = ["volatility_20d", "debt_to_equity"]

@dataclass
class AgentOpinion:
    agent: str
    probability_up: float
    rationale: str
    evidence: list

class CompanyMemory:
    """Stores only already-observed decisions/outcomes, separately by company."""
    def __init__(self):
        self.records = defaultdict(list)

    def retrieve(self, company):
        history = self.records[company]
        return history[-3:] if history else []

    def remember(self, company, record):
        self.records[company].append(record)

    def export(self):
        return {k: v for k, v in self.records.items()}

class SpecialistAgent:
    def __init__(self, name, model, features):
        self.name, self.model, self.features = name, model, features

    def analyze(self, row):
        x = pd.DataFrame([[row[f] for f in self.features]], columns=self.features)
        p = float(self.model.predict_proba(x)[0, 1])
        return AgentOpinion(
            self.name, p,
            f"{self.name} model estimates {p:.1%} probability of an upward outcome.",
            [{"feature": f, "value": float(row[f])} for f in self.features]
        )

class DevilAdvocate:
    """Challenges a proposed UP decision using risk and disagreement checks."""
    def challenge(self, opinions, risk_probability):
        probs = [o.probability_up for o in opinions]
        spread = max(probs) - min(probs)
        bullish = float(np.mean(probs)) >= 0.53
        reasons = []
        if risk_probability >= 0.65:
            reasons.append(f"high-risk probability is {risk_probability:.1%} (>=65%)")
        if spread >= 0.45:
            reasons.append(f"specialist probability spread is {spread:.2f} (>=0.45)")
        if not bullish:
            reasons.append("specialist consensus is not sufficiently bullish")
        return {"challenge": bool(reasons), "reasons": reasons, "spread": spread}

class ManagerAgent:
    def __init__(self, fundamental, technical, sentiment, risk, advocate):
        self.fundamental, self.technical = fundamental, technical
        self.sentiment, self.risk, self.advocate = sentiment, risk, advocate

    def decide(self, row, memory_context):
        opinions = [
            self.fundamental.analyze(row),
            self.technical.analyze(row),
            self.sentiment.analyze(row)
        ]
        risk_x = pd.DataFrame(
            [[row[f] for f in self.risk.features]],
            columns=self.risk.features,
        )
        risk_probability = float(self.risk.model.predict_proba(risk_x)[0, 1])
        # Equal-weight aggregation makes the decision logic transparent.
        consensus = float(np.mean([o.probability_up for o in opinions]))
        challenge = self.advocate.challenge(opinions, risk_probability)
        decision = "UP" if consensus >= 0.53 and not challenge["challenge"] else "HOLD"
        evidence_count = sum(len(o.evidence) for o in opinions)
        rationale = (
            f"Manager consensus={consensus:.3f}; risk probability={risk_probability:.3f}; "
            f"Devil's Advocate challenge={challenge['challenge']}. "
            + ("Challenges: " + "; ".join(challenge["reasons"]) if challenge["reasons"] else "No blocking challenge.")
        )
        return {
            "decision": decision, "probability_up": consensus,
            "risk_probability": risk_probability, "opinions": [asdict(o) for o in opinions],
            "challenge": challenge, "rationale": rationale,
            "evidence_count": evidence_count,
            "memory_records_retrieved": len(memory_context),
            "explanation_complete": bool(rationale and evidence_count > 0)
        }
