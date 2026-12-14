# The assembly of make, destroy, fill and sum in asm_test.mojo, without the
# assembler directives.  For another program and other functions:
#
#   sh ../asm.sh chain "blocks|block_sum"
#
# Modules in the parent directory are found as well (-I ..).
prog=${1:-asm_test}
funcs=${2:-make|destroy|fill|sum}
mojo build -I .. --emit asm "$prog.mojo" -o "$prog.s"
awk "/^\"_$prog::($funcs)/,/ret\$/" "$prog.s" |
    grep -v -E '^[[:space:]]*\.'
