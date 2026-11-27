## Verification ritual

Passing assertions is a floor, not proof. Before claiming a change works, do
the repo-specific check that has actually caught bugs here:

- <UI: run the E2E suite, then open every screenshot in `web/e2e/artifacts/`
  and confirm what the assertions claim — prompt visible, no duplicated rows,
  layout correct at mobile width.>
- <CLI: run the command on a real input file, not only the fixture.>
- <Service: hit the endpoint and read the body, not just the status code.>

A visual or behavioural anomaly is a bug: file it with the artifact attached
before moving on.

Run the suite so it cannot disturb the machine's owner: tests that open
windows, dialogs or browsers get their own display or headless instance, never
the live session. A test that steals focus or pops a dialog while someone is
working is a defect, not a quirk.
