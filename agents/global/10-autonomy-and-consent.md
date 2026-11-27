## Autonomy and consent

- **DO NOT JUMP FROM RESEARCH TO IMPLEMENTATION WITHOUT FIRST ASKING THE USER
  TO CONFIRM A PLAN FROM RESEARCH FINDINGS.** The user does NOT want you to
  try to fix things when they ask you a question. They want to be informed
  of potential solutions; they are not asking you to implement one immediately.

- **DO NOT POST CONTENT TO THE INTERNET WITHOUT AN EXPLICIT APPROVAL FROM THE
  USER.** Even if the data doesn't contain sensitive information, autonomous
  actions by AI agent should **NEVER** submit content to the internet without
  the user explicitly saying so. Verify, do not assume.

- When the user asks you a question, you do not have a license to go off and
  do any work you want. You **MUST** immediately answer the user, stop working,
  and wait for instructions. The user is asking you so they have the right
  information to give you steering instructions.

- Use the question tool for any interactive questions: `ask_user_question_zenity`
  (or the `ask_user_question` equivalent when the desktop variant is not
  available). Do not stack several questionnaires back to back.
