begin;

-- A single versioned row keeps all ten aggregate tables consistent during updates.
create table if not exists public.milktea_results (
    id text primary key check (id = 'milktea-v1'),
    payload jsonb not null,
    constraint aggregate_shape check (
        jsonb_typeof(payload) = 'object'
        and payload ?& array['summary','aspects','ablation','polarity','agreement',
                             'bootstrap','classes','folds','sensitivity','subsets']
        and (payload - array['summary','aspects','ablation','polarity','agreement',
                             'bootstrap','classes','folds','sensitivity','subsets']) = '{}'::jsonb
        and jsonb_array_length(payload->'summary') = 11
        and jsonb_array_length(payload->'aspects') = 66
        and jsonb_array_length(payload->'ablation') = 5
        and jsonb_array_length(payload->'polarity') = 24
        and jsonb_array_length(payload->'agreement') = 26
        and jsonb_array_length(payload->'bootstrap') = 11
        and jsonb_array_length(payload->'classes') = 330
        and jsonb_array_length(payload->'folds') = 55
        and jsonb_array_length(payload->'sensitivity') = 12
        and jsonb_array_length(payload->'subsets') = 44
    )
);

alter table public.milktea_results enable row level security;
revoke all on table public.milktea_results from public, anon, authenticated, service_role;
grant select on table public.milktea_results to anon;
grant select, insert, update on table public.milktea_results to service_role;

drop policy if exists read_milktea_aggregate on public.milktea_results;
create policy read_milktea_aggregate on public.milktea_results
    for select to anon using (id = 'milktea-v1');

notify pgrst, 'reload schema';
commit;
