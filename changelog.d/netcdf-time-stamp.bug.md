Closing a file could hang on several processes: each wrote the time of its own clock,
and a second that began in between made some of them wait for the others
