create extension if not exists vector with schema extensions;

create table if not exists document_chunks (
    id bigserial primary key,
    collection text not null,
    content text not null,
    metadata jsonb not null default '{}'::jsonb,
    source_hash text not null unique,
    embedding extensions.vector(384) not null,
    created_at timestamptz not null default now()
);

create index if not exists document_chunks_collection_idx
    on document_chunks (collection);

create index if not exists document_chunks_state_idx
    on document_chunks ((metadata ->> 'state'));

create index if not exists document_chunks_embedding_idx
    on document_chunks using hnsw (embedding extensions.vector_cosine_ops);
