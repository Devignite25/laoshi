#!/bin/sh

APP_HOME=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CLASSPATH="$APP_HOME/gradle/wrapper/gradle-wrapper.jar"
JAVA_COMMAND="java"
if [ -n "$JAVA_HOME" ]; then
    JAVA_COMMAND="$JAVA_HOME/bin/java"
fi
exec "$JAVA_COMMAND" -classpath "$CLASSPATH" org.gradle.wrapper.GradleWrapperMain "$@"
