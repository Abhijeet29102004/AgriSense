import os
from datetime import datetime

from fastapi import APIRouter, Form, HTTPException
from jose import jwt
from passlib.hash import bcrypt
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from database import SessionLocal, User


router = APIRouter()
JWT_SECRET = os.getenv("JWT_SECRET")
JWT_ALGORITHM = "HS256"


def create_access_token(data: dict, expires_delta: int = 3600) -> str:
    payload = data.copy()
    payload["exp"] = datetime.utcnow().timestamp() + expires_delta
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


@router.post("/signup")
def signup(
    gmail: str = Form(...), name: str = Form(...), password: str = Form(...)
):
    with SessionLocal() as session:
        user = User(gmail=gmail, name=name, password_hash=bcrypt.hash(password))
        session.add(user)
        try:
            session.commit()
        except IntegrityError:
            session.rollback()
            raise HTTPException(status_code=400, detail="Gmail already registered")
    return {"success": True, "message": "User registered successfully"}


@router.post("/login")
def login(gmail: str = Form(...), password: str = Form(...)):
    with SessionLocal() as session:
        user = session.scalar(select(User).where(User.gmail == gmail))
        if not user or not user.password_hash or not bcrypt.verify(password, user.password_hash):
            raise HTTPException(status_code=401, detail="Invalid credentials")
        token = create_access_token(
            {"user_id": user.id, "gmail": gmail, "name": user.name}
        )
    return {"success": True, "message": "Login successful", "token": token}


@router.post("/oauth")
async def oauth(
    gmail: str = Form(...),
    name: str = Form(...),
    oauth_provider: str = Form(...),
    oauth_id: str = Form(...),
):
    """Temporary compatibility endpoint; provider token verification is next."""
    with SessionLocal() as session:
        user = session.scalar(select(User).where(User.gmail == gmail))
        if not user:
            user = User(
                gmail=gmail,
                name=name,
                oauth_provider=oauth_provider,
                oauth_id=oauth_id,
            )
            session.add(user)
            try:
                session.commit()
                session.refresh(user)
            except IntegrityError:
                session.rollback()
                raise HTTPException(status_code=400, detail="Gmail already registered")

        token = create_access_token(
            {"user_id": user.id, "gmail": user.gmail, "name": user.name}
        )
    return {"success": True, "message": "OAuth login successful", "token": token}
