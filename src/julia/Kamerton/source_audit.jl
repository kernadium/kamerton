# Parse source only: never include or evaluate an audited file or load a backend.
using Base64

VERSION == v"1.13.4" || error("Julia source audit requires the selected Julia 1.13.4")
const JULIA_SOURCE_SYNTAX = Base.JuliaSyntax
const JULIA_FUNCTION_KINDS = ("function", "->", "do")
const JULIA_TYPE_KINDS = ("struct", "abstract", "primitive")
const JULIA_BRANCH_KINDS =
    ("if", "elseif", "in", "filter", "while", "catch", "?", "&&", "||")

function source_audit_children(node)
    children = JULIA_SOURCE_SYNTAX.children(node)
    return children === nothing ? () : children
end

node_kind(node) = string(JULIA_SOURCE_SYNTAX.kind(node))
node_text(node) = String(JULIA_SOURCE_SYNTAX.sourcetext(node))

function source_audit_branch_count(node)
    kind = string(JULIA_SOURCE_SYNTAX.kind(node))
    kind in (JULIA_FUNCTION_KINDS..., JULIA_TYPE_KINDS..., "quote") && return 0
    return Int(kind in JULIA_BRANCH_KINDS) + sum(
        source_audit_branch_count(child) for child in source_audit_children(node);
        init = 0,
    )
end

function source_audit_emit_span(index, node, category)
    syntax = JULIA_SOURCE_SYNTAX
    children = source_audit_children(node)
    first_line = syntax.source_line(node)
    last_line = syntax.source_line(syntax.sourcefile(node), syntax.last_byte(node))
    name =
        isempty(children) ? string(syntax.kind(node)) :
        String(syntax.sourcetext(first(children)))
    complexity = category == "function" ? 1 + source_audit_branch_count(last(children)) : 0
    println(
        join(
            (
                index,
                category,
                first_line,
                last_line - first_line + 1,
                complexity,
                base64encode(name),
            ),
            '\t',
        ),
    )
end

function source_audit_visit(index, node)
    kind = string(JULIA_SOURCE_SYNTAX.kind(node))
    if kind in JULIA_FUNCTION_KINDS
        source_audit_emit_span(index, node, "function")
    elseif kind in JULIA_TYPE_KINDS
        source_audit_emit_span(index, node, "class")
    end
    for child in source_audit_children(node)
        source_audit_visit(index, child)
    end
    return nothing
end

function source_audit_excluded!(ranges, node)
    syntax = JULIA_SOURCE_SYNTAX
    kind = string(syntax.kind(node))
    children = source_audit_children(node)
    if kind in ("using", "import")
        push!(ranges, syntax.first_byte(node):syntax.last_byte(node))
        return nothing
    elseif kind == "doc" && !isempty(children)
        documentation = first(children)
        push!(ranges, syntax.first_byte(documentation):syntax.last_byte(documentation))
    end
    for child in children
        source_audit_excluded!(ranges, child)
    end
    return nothing
end

function source_audit_code_lines(source, tree)
    syntax = JULIA_SOURCE_SYNTAX
    excluded = UnitRange{Int}[]
    source_audit_excluded!(excluded, tree)
    positions = Set{Int}()
    sourcefile = syntax.sourcefile(tree)
    for token in syntax.tokenize(source)
        string(syntax.kind(token)) in ("Comment", "Whitespace", "NewlineWs", ";") &&
            continue
        isempty(token.range) && continue
        any(range -> first(token.range) in range && last(token.range) in range, excluded) &&
            continue
        first_line = syntax.source_line(sourcefile, first(token.range))
        last_line = syntax.source_line(sourcefile, last(token.range))
        union!(positions, first_line:last_line)
    end
    return sort!(collect(positions))
end

function dependency_emit(index, category, node, name)
    println(
        join(
            (index, category, JULIA_SOURCE_SYNTAX.source_line(node), base64encode(name)),
            '\t',
        ),
    )
end

function dependency_binding_names(node)
    kind = string(JULIA_SOURCE_SYNTAX.kind(node))
    children = source_audit_children(node)
    kind == "Identifier" && return Set((String(JULIA_SOURCE_SYNTAX.sourcetext(node)),))
    kind in ("::", "=", "kw", "...", "where") &&
        !isempty(children) &&
        return dependency_binding_names(first(children))
    kind in ("tuple", "parameters") || return Set{String}()
    return union(Set{String}(), (dependency_binding_names(child) for child in children)...)
end

function dependency_signature(node)
    kind = string(JULIA_SOURCE_SYNTAX.kind(node))
    children = source_audit_children(node)
    kind in ("where", "::") &&
        !isempty(children) &&
        return dependency_signature(first(children))
    kind == "call" && !isempty(children) || return nothing
    return node
end

function dependency_local_names(node)
    kind = string(JULIA_SOURCE_SYNTAX.kind(node))
    children = source_audit_children(node)
    kind in ("->", "do", "quote", "module") && return Set{String}()
    names = Set{String}()
    signature = isempty(children) ? nothing : dependency_signature(first(children))
    if kind == "function" || (kind == "=" && signature !== nothing)
        signature === nothing && return names
        return dependency_binding_names(first(source_audit_children(signature)))
    end
    kind in ("=", "in", "iteration") &&
        !isempty(children) &&
        union!(names, dependency_binding_names(first(children)))
    for child in children
        union!(names, dependency_local_names(child))
    end
    return names
end

function dependency_function(index, node, locals, module_aliases; global_scope = true)
    children = source_audit_children(node)
    signature = dependency_signature(first(children))
    if signature === nothing && node_kind(first(children)) == "Identifier"
        global_scope &&
            dependency_emit(index, "declaration", node, node_text(first(children)))
        return nothing
    end
    signature === nothing &&
        return dependency_emit(index, "unsupported", node, "unknown function signature")
    arguments = source_audit_children(signature)
    callee = node_text(first(arguments))
    # Extending a generic depends on its declaring owner even with an empty body.
    dependency_visit(index, first(arguments), locals; global_scope = false, module_aliases)
    dependency_emit(index, "body", node, callee)
    global_scope && dependency_emit(index, "definition", node, callee)
    names = copy(locals)
    for argument in Iterators.drop(arguments, 1)
        union!(names, dependency_binding_names(argument))
    end
    union!(names, dependency_local_names(last(children)))
    aliases = copy(module_aliases)
    for argument in Iterators.drop(arguments, 1), name in dependency_binding_names(argument)
        delete!(aliases, name)
    end
    for argument in Iterators.drop(arguments, 1)
        dependency_visit(
            index,
            argument,
            names;
            global_scope = false,
            module_aliases = aliases,
        )
    end
    dependency_visit(
        index,
        last(children),
        names;
        global_scope = false,
        module_aliases = aliases,
    )
    return nothing
end

function dependency_call(index, node)
    children = source_audit_children(node)
    isempty(children) && return false
    syntax = JULIA_SOURCE_SYNTAX
    callee = String(syntax.sourcetext(first(children)))
    if callee == "include"
        parts = source_audit_children(last(children))
        if length(children) == 2 &&
           string(syntax.kind(last(children))) == "string" &&
           length(parts) == 1 &&
           string(syntax.kind(first(parts))) == "String"
            dependency_emit(index, "include", node, String(syntax.sourcetext(first(parts))))
        else
            dependency_emit(index, "unsupported", node, "dynamic include")
        end
        return true
    end
    if callee in (
        "eval",
        "Base.eval",
        "include_string",
        "Base.include_string",
        "require",
        "Base.require",
    )
        dependency_emit(index, "unsupported", node, "dynamic source loading")
        return true
    end
    return false
end

function dependency_leaf(index, node, locals, module_aliases)
    syntax = JULIA_SOURCE_SYNTAX
    kind = string(syntax.kind(node))
    text = String(syntax.sourcetext(node))
    if kind in ("using", "import")
        dependency_emit(index, "import", node, text)
    elseif kind in ("Identifier", ".")
        root = first(split(text, '.'))
        if kind == "." && haskey(module_aliases, root)
            resolved = module_aliases[root] * text[nextind(text, lastindex(root)):end]
            dependency_emit(index, "reference", node, resolved)
        elseif !(root in locals)
            dependency_emit(index, "reference", node, text)
        end
    elseif kind == "quote"
        return true
    elseif kind == "macrocall" && occursin(r"^@(?:eval|require)\b", text)
        dependency_emit(index, "unsupported", node, "dynamic macro source loading")
    else
        return false
    end
    return true
end

function dependency_definition(index, node, global_scope)
    kind = node_kind(node)
    children = source_audit_children(node)
    isempty(children) && return nothing
    if kind in JULIA_TYPE_KINDS
        name = first(split(strip(node_text(first(children))), r"[\s{<]"))
        dependency_emit(index, "definition", node, name)
    elseif kind == "=" && global_scope && node_kind(first(children)) == "Identifier"
        dependency_emit(index, "definition", node, node_text(first(children)))
    end
    return nothing
end

function _unwrap_const_field(node)
    parts = source_audit_children(node)
    return node_kind(node) == "const" && length(parts) == 1 ? first(parts) : node
end

function _is_struct_field_default(node)
    parts = source_audit_children(node)
    return node_kind(node) == "=" &&
           length(parts) == 2 &&
           node_kind(first(parts)) in ("Identifier", "::")
end

function dependency_field_type(index, raw_field, locals, module_aliases)
    field = _unwrap_const_field(raw_field)
    parts = source_audit_children(field)
    kind = node_kind(field)
    if _is_struct_field_default(field)
        dependency_field_type(index, first(parts), locals, module_aliases)
        # A default's RHS remains executable: same-named global calls are real edges.
        dependency_visit(index, last(parts), locals; global_scope = false, module_aliases)
    elseif kind == "::" && length(parts) == 2
        # A field binding is not a read of a same-spelled global function.
        dependency_visit(index, last(parts), locals; global_scope = false, module_aliases)
    elseif kind != "Identifier"
        dependency_visit(index, field, locals; global_scope = false, module_aliases)
    end
    return nothing
end

function dependency_type(index, node, locals, module_aliases)
    children = source_audit_children(node)
    dependency_definition(index, node, true)
    signature = first(children)
    names = copy(locals)
    push!(names, first(split(strip(node_text(signature)), r"[\s{<]")))
    for child in source_audit_children(last(children))
        dependency_field_type(index, child, names, module_aliases)
    end
    # A subtype annotation remains a real dependency, unlike the defined type name.
    node_kind(signature) == "<:" && dependency_visit(
        index,
        last(source_audit_children(signature)),
        names;
        global_scope = false,
        module_aliases,
    )
    return nothing
end

function dependency_lambda(index, node, locals, module_aliases)
    children = source_audit_children(node)
    names = union(locals, dependency_binding_names(first(children)))
    union!(names, dependency_local_names(last(children)))
    aliases = copy(module_aliases)
    for name in dependency_binding_names(first(children))
        delete!(aliases, name)
    end
    dependency_visit(
        index,
        first(children),
        names;
        global_scope = false,
        module_aliases = aliases,
    )
    dependency_visit(
        index,
        last(children),
        names;
        global_scope = false,
        module_aliases = aliases,
    )
    return nothing
end

function dependency_enum(index, node, locals, module_aliases)
    children = source_audit_children(node)
    length(children) >= 3 || return false
    String(JULIA_SOURCE_SYNTAX.sourcetext(first(children))) == "@enum" || return false
    name = first(split(strip(String(JULIA_SOURCE_SYNTAX.sourcetext(children[2]))), "::"))
    dependency_emit(index, "definition", children[2], name)
    members =
        string(JULIA_SOURCE_SYNTAX.kind(last(children))) == "block" ?
        source_audit_children(last(children)) : children[3:end]
    for member in members
        bindings = dependency_binding_names(member)
        for binding in bindings
            dependency_emit(index, "definition", member, binding)
        end
        dependency_visit(
            index,
            member,
            union(locals, bindings);
            global_scope = false,
            module_aliases,
        )
    end
    return true
end

function dependency_namedtuple_macro(index, node, locals, module_aliases)
    children = source_audit_children(node)
    length(children) == 2 || return false
    node_text(first(children)) in ("@NamedTuple", "Base.@NamedTuple") || return false
    body = last(children)
    node_kind(body) in ("braces", "block") || return false
    for field in source_audit_children(body)
        dependency_field_type(index, field, locals, module_aliases)
    end
    return true
end

function dependency_namedtuple_type(index, node, locals, module_aliases)
    children = source_audit_children(node)
    length(children) >= 2 || return false
    node_text(first(children)) in ("NamedTuple", "Core.NamedTuple", "Base.NamedTuple") ||
        return false
    names_arg = children[2]
    is_literal =
        node_kind(names_arg) == "tuple" &&
        all(part -> node_kind(part) == "quote", source_audit_children(names_arg))
    for arg in children[(is_literal ? 3 : 2):end]
        dependency_visit(index, arg, locals; global_scope = false, module_aliases)
    end
    return true
end

function dependency_scoped_form(index, node, locals, module_aliases)
    kind = string(JULIA_SOURCE_SYNTAX.kind(node))
    if kind == "struct"
        dependency_type(index, node, locals, module_aliases)
        return true
    elseif kind in ("->", "do")
        dependency_lambda(index, node, locals, module_aliases)
        return true
    elseif kind == "macrocall"
        return dependency_enum(index, node, locals, module_aliases) ||
               dependency_namedtuple_macro(index, node, locals, module_aliases)
    elseif kind == "curly"
        return dependency_namedtuple_type(index, node, locals, module_aliases)
    end
    return false
end

function dependency_module_alias(node, module_aliases)
    children = source_audit_children(node)
    string(JULIA_SOURCE_SYNTAX.kind(node)) == "=" &&
    length(children) == 2 &&
    string(JULIA_SOURCE_SYNTAX.kind(first(children))) == "Identifier" || return false
    name = String(JULIA_SOURCE_SYNTAX.sourcetext(first(children)))
    value = String(JULIA_SOURCE_SYNTAX.sourcetext(last(children)))
    if value == "Kamerton"
        module_aliases[name] = value
        return true
    end
    delete!(module_aliases, name)
    return false
end

function dependency_is_function(node)
    kind = string(JULIA_SOURCE_SYNTAX.kind(node))
    children = source_audit_children(node)
    return kind == "function" || (
        kind == "=" &&
        !isempty(children) &&
        dependency_signature(first(children)) !== nothing
    )
end

function dependency_iteration(index, node)
    kind = string(JULIA_SOURCE_SYNTAX.kind(node))
    kind in ("for", "while", "generator", "comprehension") &&
        dependency_emit(index, "iteration", node, kind)
    return nothing
end

function dependency_visit(
    index,
    node,
    locals = Set{String}();
    global_scope = true,
    module_aliases = Dict{String,String}(),
)
    kind = string(JULIA_SOURCE_SYNTAX.kind(node))
    children = source_audit_children(node)
    dependency_iteration(index, node)
    dependency_scoped_form(index, node, locals, module_aliases) && return nothing
    dependency_leaf(index, node, locals, module_aliases) && return nothing
    if dependency_is_function(node)
        return dependency_function(index, node, locals, module_aliases; global_scope)
    end
    dependency_module_alias(node, module_aliases) && return nothing
    kind == "call" && dependency_call(index, node) && return nothing
    dependency_definition(index, node, global_scope)
    for child in children
        dependency_visit(index, child, locals; global_scope, module_aliases)
    end
    return nothing
end

const DEPENDENCY_MODE = !isempty(ARGS) && first(ARGS) == "--dependencies"
const SOURCE_AUDIT_PATHS = DEPENDENCY_MODE ? ARGS[2:end] : ARGS
for (index, path) in enumerate(SOURCE_AUDIT_PATHS)
    try
        source = read(path, String)
        tree = JULIA_SOURCE_SYNTAX.parseall(
            JULIA_SOURCE_SYNTAX.SyntaxNode,
            source;
            filename = path,
        )
        if DEPENDENCY_MODE
            dependency_visit(index, tree)
        else
            println(index, "\tcode\t", join(source_audit_code_lines(source, tree), ','))
            source_audit_visit(index, tree)
        end
        println(index, "\tcomplete")
    catch error
        println(index, "\terror\t", base64encode(sprint(showerror, error)))
    end
end
