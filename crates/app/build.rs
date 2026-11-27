fn main() {
    slint_build::compile("ui/app.slint").expect("slint build failed");

    // Give the Windows executable its icon and version information.
    #[cfg(windows)]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("../../assets/icon.ico");
        res.set("ProductName", "DeepBryo");
        res.set("FileDescription", "DeepBryo");
        if let Err(e) = res.compile() {
            println!("cargo:warning=could not embed the Windows icon: {e}");
        }
    }
}
