git ls-files -i -z --exclude-from=.gitignore | xargs -0 git rm --cached



git仓库中子文件夹中的.gitignore文件也会忽略需要提交的文件。