import uuid

from fastapi import APIRouter, Form, Query
from sqlalchemy import delete, select

from database import Chat, Message, SessionLocal


router = APIRouter()


@router.post("/user/new_chat")
def new_chat(user_id: str = Form(...), title: str = Form("New Chat")):
    chat_id = str(uuid.uuid4())
    with SessionLocal() as session:
        session.add(Chat(id=chat_id, user_id=user_id, title=title))
        session.commit()
    return {"chat_id": chat_id, "title": title}


@router.get("/user/chats")
def get_chats(user_id: str = Query(...)):
    with SessionLocal() as session:
        chats = session.scalars(
            select(Chat).where(Chat.user_id == user_id).order_by(Chat.created_at.desc())
        ).all()
    return {
        "chats": [
            {"chat_id": chat.id, "title": chat.title, "created_at": chat.created_at}
            for chat in chats
        ]
    }


@router.get("/user/chat_history")
def get_chat_history(chat_id: str = Query(...)):
    with SessionLocal() as session:
        rows = session.scalars(
            select(Message).where(Message.chat_id == chat_id).order_by(Message.id.asc())
        ).all()
    return {
        "history": [
            {"role": row.role, "content": row.content, "timestamp": row.timestamp}
            for row in rows
        ]
    }


@router.get("/user/history")
def get_user_history(user_id: str = Query(...), limit: int = Query(50, le=100)):
    with SessionLocal() as session:
        rows = session.scalars(
            select(Message)
            .where(Message.user_id == user_id)
            .order_by(Message.id.desc())
            .limit(limit)
        ).all()
    return {
        "history": [
            {"role": row.role, "content": row.content, "timestamp": row.timestamp}
            for row in rows
        ]
    }


@router.delete("/user/history")
def delete_user_history(user_id: str = Query(...)):
    with SessionLocal() as session:
        session.execute(delete(Message).where(Message.user_id == user_id))
        session.commit()
    return {"success": True, "message": "Chat history deleted."}


@router.post("/user/update_chat_title")
def update_chat_title(chat_id: str = Form(...), title: str = Form(...)):
    short_title = " ".join(title.strip().split()[:8])
    if len(short_title) > 40:
        short_title = short_title[:40].rstrip() + "..."

    with SessionLocal() as session:
        chat = session.get(Chat, chat_id)
        if chat:
            chat.title = short_title
            session.commit()
    return {"success": True}
