"""Layer 8 — Authentication and role-based access control.

JWT (HS256) bearer tokens carry a role claim and the entity the user acts for (a delivery area, a supplier company,
an importer, a fleet company or a driver). Every role has its own screen and its own agent: consumers, supplier
companies, importers and manufacturers, fleet owners and drivers; developers can call every endpoint and an
administrator operates the platform. Demo users exist only for the prototype (password = username); in production,
identity would come from an external provider.
"""

from __future__ import annotations

import os
import time

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

SECRET = os.environ.get("AGENTIC_SCM_SECRET", "dev-only-secret-change-me-32-bytes-long!!")
ALGO = "HS256"
TOKEN_MINUTES = 240

ROLES = ("consumer", "supplier", "importer", "fleet_owner", "driver", "retailer", "developer", "admin")

# Fictional names; any resemblance to real firms or people is coincidental.
DRIVERS = ["Tunde Bakare", "Chinedu Okafor", "Musa Abdullahi", "Emeka Nwosu", "Sola Adeyemi", "Ibrahim Yusuf",
           "Kelechi Eze", "Femi Ogunleye", "Uche Obi", "Segun Alabi", "Aliyu Bello", "Ngozi Uzor", "Kunle Ajayi",
           "Bayo Olatunji", "Ifeanyi Okeke", "Yemi Adebayo", "Sani Garba", "Obinna Chukwu", "Dapo Oyelaran",
           "Hassan Lawal", "Chidi Nnamdi", "Wale Ogundipe", "Gbenga Afolabi", "Zainab Musa", "Tobi Adewale",
           "Nonso Ibe", "Rasheed Balogun"]

DEMO_USERS = {  # username: (password, role, entity)
    "consumer1": ("consumer1", "consumer", "R06"),     # shopper in Yaba
    "consumer2": ("consumer2", "consumer", "R17"),     # shopper in Lekki Phase 1
    "eko": ("eko", "supplier", "C1"),
    "lagoon": ("lagoon", "supplier", "C2"),
    "mainland": ("mainland", "supplier", "C3"),
    "atlantic": ("atlantic", "importer", "U1"),
    "tincan": ("tincan", "importer", "U2"),
    "agbara": ("agbara", "importer", "U3"),
    "mile12": ("mile12", "importer", "U4"),
    "swiftride": ("swiftride", "fleet_owner", "F1"),
    "kobo": ("kobo", "fleet_owner", "F2"),
    "retailer1": ("retailer1", "retailer", "R01"),
    "dev1": ("dev1", "developer", None),
    "admin": ("admin", "admin", None),
    **{n.split()[0].lower(): (n.split()[0].lower(), "driver", n) for n in DRIVERS},
}

# Endpoint groups -> roles allowed (admin and developer are added everywhere).
ACCESS = {
    "inventory_read": {"retailer", "supplier", "importer"},
    "inventory_write": {"retailer", "supplier"},
    "fleet_read": {"fleet_owner", "driver", "supplier"},
    "fleet_write": {"fleet_owner", "driver"},
    "track": {"consumer", "retailer", "supplier", "fleet_owner", "driver"},
    "consumer_order": {"consumer", "retailer"},
    "stock_query": {"consumer", "retailer", "supplier", "importer"},
    "decisions": {"retailer", "supplier", "importer", "fleet_owner", "driver"},
    "market": {"consumer", "retailer", "supplier", "importer", "fleet_owner", "driver"},
    "consumer": {"consumer"},
    "supplier": {"supplier"},
    "importer": {"importer"},
    "fleet_owner": {"fleet_owner"},
    "driver": {"driver"},
    "operate": set(),          # admin only (plus developer)
    "simulate": set(),
}

_bearer = HTTPBearer(auto_error=False)


def issue_token(username: str, password: str) -> dict:
    username = username.strip().lower()
    user = DEMO_USERS.get(username)
    if user is None or user[0] != password:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid credentials")
    now = int(time.time())
    claims = {"sub": username, "role": user[1], "entity": user[2], "iat": now, "exp": now + TOKEN_MINUTES * 60}
    return {"access_token": jwt.encode(claims, SECRET, algorithm=ALGO), "token_type": "bearer",
            "role": user[1], "entity": user[2], "expires_in": TOKEN_MINUTES * 60}


def current_user(cred: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict:
    if cred is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token")
    try:
        return jwt.decode(cred.credentials, SECRET, algorithms=[ALGO])
    except jwt.PyJWTError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"invalid token: {exc}") from exc


def require(group: str):
    allowed = ACCESS[group] | {"admin", "developer"}

    def dep(user: dict = Depends(current_user)) -> dict:
        if user.get("role") not in allowed:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"role '{user.get('role')}' cannot access {group}")
        return user
    return dep
