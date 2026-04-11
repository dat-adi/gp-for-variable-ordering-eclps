:- lib(ic).
:- lib(ic_global).

% ─── ECLiPSe compatibility (SWI-Prolog predicates not in ECLiPSe) ────────────

numlist(Lo, Hi, List) :-
    ( for(I, Lo, Hi), foreach(I, List) do true ).

pairs_keys_values(Pairs, Keys, Values) :-
    ( foreach(K-V, Pairs), foreach(K, Keys), foreach(V, Values) do true ).

max_member(Max, [H|T]) :-
    ( foreach(X, T), fromto(H, Acc, NewAcc, Max) do
        ( X @> Acc -> NewAcc = X ; NewAcc = Acc ) ).

include(_, [], []).
include(Goal, [H|T], Result) :-
    ( call(Goal, H) -> Result = [H|Rest] ; Result = Rest ),
    include(Goal, T, Rest).

% ─── Trace infrastructure ────────────────────────────────────────────────────
% Trace entries are written to stdout as Prolog terms, one per line.
% Python reads and parses these lines.
%
% Format (v2 — subtree BT tracking):
%   TRACE <GraphId> <Depth> <ChosenVertex> f(<Deg>,<Sat>,<Dom>) [v(<Vid>,<D>,<S>,<Dom>),...] <BtAtEntry>
%   BACKTRACK
%   RESULT <GraphId> <satisfiable|unsatisfiable> <NBacktracks>
%
% BtAtEntry is the global backtrack counter value at the moment this branch
% point was created.  Python computes subtree_bt as:
%   subtree_bt(i) = BtAtEntry(next branch at depth <= depth_i) - BtAtEntry(i)
% For the last branch at each depth level, uses the RESULT backtrack count.

:- dynamic backtrack_count/1.

backtrack_count(0).

emit_trace_entry(GraphId, Depth, Vertex, Features, CandFeaturesWithVids, BtAtEntry) :-
    printf('TRACE %w %w %w %w %w %w%n',
           [GraphId, Depth, Vertex, Features, CandFeaturesWithVids, BtAtEntry]),
    flush(stdout).

emit_backtrack :-
    retract(backtrack_count(N)),
    N1 is N + 1,
    assert(backtrack_count(N1)),
    writeln('BACKTRACK'),
    flush(stdout).

emit_result(GraphId, Satisfiable, NBacktracks) :-
    printf('RESULT %w %w %w%n', [GraphId, Satisfiable, NBacktracks]),
    flush(stdout).

% ─── Graph representation ────────────────────────────────────────────────────
% Edges passed in as a list of e(U,V) terms.
% build_adj/3: constructs an adjacency list as a list of adj(V, Neighbors).

build_adj(N, Edges, AdjList) :-
    numlist(1, N, Vertices),
    maplist(build_adj_vertex(Edges), Vertices, AdjList).

build_adj_vertex(Edges, V, adj(V, Nbrs)) :-
    findall(U, (member(e(V,U), Edges) ; member(e(U,V), Edges)), Nbrs).

% ─── Feature extraction ──────────────────────────────────────────────────────
% degree(V, AdjList, Degree)
degree(V, AdjList, Degree) :-
    member(adj(V, Nbrs), AdjList),
    length(Nbrs, Degree).

% saturation: number of distinctly colored neighbors (neighbors with assigned color)
saturation(V, AdjList, Colors, Sat) :-
    member(adj(V, Nbrs), AdjList),
    include(is_colored(Colors), Nbrs, ColoredNbrs),
    maplist(get_color(Colors), ColoredNbrs, NbrColors),
    sort(NbrColors, DistinctColors),
    length(DistinctColors, Sat).

is_colored(Colors, V) :-
    member(color(V, C), Colors),
    nonvar(C).

get_color(Colors, V, C) :-
    member(color(V, C), Colors).

% domain_size: remaining values in domain of V's color variable
domain_size(ColorVarStructs, V, Size) :-
    member(cv(V, CV), ColorVarStructs),
    ( integer(CV) -> Size = 1 ; ic:get_domain_size(CV, Size) ).

extract_features(V, AdjList, ColorVars, AssignedColors, f(Deg, Sat, DomSize)) :-
    degree(V, AdjList, Deg),
    saturation(V, AdjList, AssignedColors, Sat),
    domain_size(ColorVars, V, DomSize).

% Helper for maplist/3: argument order with V and F last.
extract_features_v(AdjList, ColorVars, AssignedColors, V, F) :-
    extract_features(V, AdjList, ColorVars, AssignedColors, F).

% Helper that includes the vertex ID in the feature term: v(Vid, Deg, Sat, Dom).
% Used for candidate emission so Python can do state-based matching.
extract_features_with_vid(AdjList, ColorVars, AssignedColors, V, v(V, Deg, Sat, DomSize)) :-
    extract_features(V, AdjList, ColorVars, AssignedColors, f(Deg, Sat, DomSize)).

% ─── DSATUR variable selection ───────────────────────────────────────────────
% Select uncolored vertex with highest saturation; break ties by degree.

dsatur_select(Uncolored, AdjList, AssignedColors, BestVertex) :-
    maplist(vertex_score(AdjList, AssignedColors), Uncolored, Scored),
    max_member(score(_, BestVertex), Scored).

vertex_score(AdjList, AssignedColors, V, score(Score, V)) :-
    saturation(V, AdjList, AssignedColors, Sat),
    degree(V, AdjList, Deg),
    Score is Sat * 1000 + Deg.

% ─── Helper: build cv/2 struct from V-CV pair ────────────────────────────────
pair_to_cv(V-CV, cv(V, CV)).

% ─── 3-coloring solver with trace emission ───────────────────────────────────

solve_3color(GraphId, N, Edges) :-
    build_adj(N, Edges, AdjList),
    numlist(1, N, Vertices),

    % Create color variables in domain {1,2,3}, paired with vertex ids
    length(ColorDomVars, N),
    ColorDomVars :: 1..3,
    pairs_keys_values(VCPairs, Vertices, ColorDomVars),
    maplist(pair_to_cv, VCPairs, ColorVarStructs),

    % Post difference constraints for each edge
    post_constraints(Edges, VCPairs),

    % Run DSATUR search with trace
    search_dsatur(GraphId, Vertices, AdjList, ColorVarStructs, VCPairs, 0, []),

    backtrack_count(NB),
    emit_result(GraphId, satisfiable, NB).

solve_3color(GraphId, _, _) :-
    backtrack_count(NB),
    emit_result(GraphId, unsatisfiable, NB).

post_constraints([], _).
post_constraints([e(U,V)|Rest], VCPairs) :-
    member(U-CU, VCPairs),
    member(V-CV, VCPairs),
    CU #\= CV,
    post_constraints(Rest, VCPairs).

% indomain_counted/1: labels a variable, counting each retry (backtrack into it) as a backtrack.
indomain_counted(CV) :-
    indomain(CV).
indomain_counted(_) :-
    emit_backtrack,
    fail.

search_dsatur(_, [], _, _, _, _, _) :- !.
search_dsatur(GraphId, Uncolored, AdjList, ColorVarStructs, VCPairs, Depth, AssignedColors) :-
    dsatur_select(Uncolored, AdjList, AssignedColors, Chosen),
    extract_features(Chosen, AdjList, ColorVarStructs, AssignedColors, Features),
    subtract(Uncolored, [Chosen], Unchosen),
    maplist(extract_features_with_vid(AdjList, ColorVarStructs, AssignedColors), Unchosen, CandFeaturesWithVids),
    backtrack_count(BtAtEntry),
    emit_trace_entry(GraphId, Depth, Chosen, Features, CandFeaturesWithVids, BtAtEntry),

    member(Chosen-ChosenCV, VCPairs),
    indomain_counted(ChosenCV),

    NewAssigned = [color(Chosen, ChosenCV)|AssignedColors],
    Depth1 is Depth + 1,
    search_dsatur(GraphId, Unchosen, AdjList, ColorVarStructs, VCPairs, Depth1, NewAssigned).

% ─── Entry point ─────────────────────────────────────────────────────────────
% Python writes a temp file defining:
%   graph_input(GraphId, N, Edges).
% Then invokes: eclipse -f solver_trace.ecl -f input_GRAPHID.ecl
% initialization/1 fires after both files are loaded.

main :-
    graph_input(GraphId, N, Edges),
    retract(backtrack_count(_)),
    assert(backtrack_count(0)),
    ( solve_3color(GraphId, N, Edges) -> true ; true ),
    halt.
main :-
    printf(stderr, 'ERROR: main/0 failed (graph_input/3 fact missing?)%n', []),
    halt(1).

% Entry point called via: eclipse -f solver_trace.ecl -f <fact_file> -e main
