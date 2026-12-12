% ==============================================================================
% university_kb.pl — Prolog Knowledge Base for Task 3 (Parts C, D, and E)
% Module: CEM729 Principles of Artificial Intelligence
%
% Syntax notes (from Tutorial 6):
% - Atoms (named constants) start lowercase: dr_silva, kamal, artificial_intelligence
% - Variables start uppercase: X, L, C, S
% - Every fact and rule ends with a period '.'
% - Comma ',' means logical AND; ':-' means IF (Head :- Body)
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

% Rule 1: "Every student who studies Artificial Intelligence is a Computer Science student."
%
% Design & Viva note:
% Studying a course implies student status in this domain:
%   student(X) :- studies(X, C), course(C).
% Writing computer_science_student(X) directly against studies(X, artificial_intelligence)
% lets forward and backward chaining resolve in one rule step to the known fact
% studies(kamal, artificial_intelligence), matching Parts D and E cleanly.
student(X) :-
    studies(X, C),
    course(C).

computer_science_student(X) :-
    studies(X, artificial_intelligence).

% Rule 2: "If a lecturer teaches a course and a student studies that course,
%          then the lecturer teaches that student."
%
% Design & Viva note:
% A separate predicate teaches_student(L, S) is used instead of overloading teaches(L, C)
% so course-teaching and student-teaching stay unambiguous (matching Tutorial 6's
% teaches(L, M) vs. lecturer_of(L, S) convention).
teaches_student(L, S) :-
    lecturer(L),
    teaches(L, C),
    course(C),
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
