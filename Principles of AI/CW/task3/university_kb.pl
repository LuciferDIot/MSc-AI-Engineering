% ==============================================================================
% university_kb.pl : Prolog Knowledge Base for Task 3 (Parts C, D, and E)
% Module: CEM729 Principles of Artificial Intelligence
%
% Syntax notes (from Tutorial 6):
% - Atoms (named constants) start lowercase: dr_silva, kamal, artificial_intelligence
% - Variables start uppercase: X, L, C, S
% - Every fact and rule ends with a period '.'
% - Comma ',' means logical AND, and ':-' means IF (Head :- Body)
% - Queries are run at the ?- prompt (not executed as top-level directives here).
% ==============================================================================

% ---- FACTS (the 4 specific facts required in Part C) ----

% I. Dr. Silva is a lecturer.
lecturer(dr_silva).

% II. Dr. Silva teaches Artificial Intelligence.
teaches(dr_silva, artificial_intelligence).

% III. Kamal studies Artificial Intelligence.
studies(kamal, artificial_intelligence).

% IV. Artificial Intelligence is a course.
course(artificial_intelligence).


% ---- RULES ----

% Domain axiom & required rules:
% Studying a course implies student status in this domain:
%   student(X) :- studies(X, C), course(C).
% Calling student(X) inside both rules keeps Prolog resolution aligned step-for-step
% with Parts B, D, and E without leaving student(kamal) isolated.
student(X) :-
    studies(X, C),
    course(C).

% Rule 1: "Every student who studies Artificial Intelligence is a Computer Science student."
computer_science_student(X) :-
    student(X),
    studies(X, artificial_intelligence).

% Rule 2: "If a lecturer teaches a course and a student studies that course,
%          then the lecturer teaches that student."
% A separate predicate teaches_student(L, S) is used instead of overloading teaches(L, C)
% so course-teaching and student-teaching stay unambiguous (matching Tutorial 6's
% teaches(L, M) vs. lecturer_of(L, S) convention).
teaches_student(L, S) :-
    lecturer(L),
    course(C),
    student(S),
    teaches(L, C),
    studies(S, C).


% ==============================================================================
% EXAMPLE QUERIES TO RUN AT THE SWI-PROLOG / SWISH PROMPT (?-):
%
%   ?- computer_science_student(kamal).
%   % Expected output: true.
%
%   ?- teaches_student(dr_silva, kamal).
%   % Expected output: true.
%
%   ?- computer_science_student(X).
%   % Expected output: X = kamal.
% ==============================================================================
