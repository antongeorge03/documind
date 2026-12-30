import base64
import hashlib
import hmac
import os
import time

import jwt

HOURS = 12


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"{base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def password_ok(password: str, stored: str) -> bool:
    salt = base64.b64decode(stored.split("$")[0])
    return hmac.compare_digest(hash_password(password, salt), stored)


# Checked when the user does not exist, so a wrong name takes as long as a wrong password.
NOBODY = hash_password("nobody")


def make_token(user: int, secret: str) -> str:
    return jwt.encode({"sub": str(user), "exp": int(time.time()) + HOURS * 3600}, secret, algorithm="HS256")


def read_token(token: str, secret: str) -> int | None:
    try:
        return int(jwt.decode(token, secret, algorithms=["HS256"], options={"require": ["exp", "sub"]})["sub"])
    except (jwt.InvalidTokenError, ValueError):
        return None
